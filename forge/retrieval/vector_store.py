"""
forge/retrieval/vector_store.py
--------------------------------
ChromaDB-backed vector store for document retrieval.
Uses local sentence-transformers embeddings (no API cost).
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from forge.config import settings
from forge.retrieval.document_loader import RawDocument

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if",
    "in", "is", "it", "its", "may", "me", "my", "of", "on", "or", "our", "should",
    "that", "the", "their", "them", "there", "these", "they", "this", "to", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
})


def tokenize_for_retrieval(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer that removes stopwords cleanly."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return filtered if filtered else tokens


class FastDeterministicEmbedding(EmbeddingFunction[Documents]):
    """
    Zero-network, deterministic embedding function.
    Combines stopword-filtered word hashes and 4-char subword n-grams with
    log-TF damping for strong offline semantic + morphological matching.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str) -> int:
        return int(hashlib.md5(feature.encode("utf-8")).hexdigest(), 16) % self.dim

    def __call__(self, input: Documents) -> Embeddings:
        embeddings = []
        for text in input:
            vec = np.zeros(self.dim, dtype=np.float32)
            tokens = tokenize_for_retrieval(text)
            counts: dict[str, float] = {}
            for w in tokens:
                counts[w] = counts.get(w, 0.0) + 1.0
                # Add 4-char subword n-grams so inflections (leave/leaves, reimburse/reimbursement) match
                if len(w) >= 5:
                    for i in range(len(w) - 3):
                        sub = f"~{w[i:i + 4]}"
                        counts[sub] = counts.get(sub, 0.0) + 0.4

            for feat, raw_tf in counts.items():
                weight = 1.0 + math.log(raw_tf) if raw_tf >= 1.0 else raw_tf
                vec[self._hash_feature(feat)] += weight

            norm = np.linalg.norm(vec)
            if norm > 0:
                vec /= norm
            embeddings.append(vec.tolist())
        return embeddings

    def embed_query(self, input: Any) -> Embeddings:
        if isinstance(input, str):
            input = [input]
        return self(input)

    def embed_documents(self, input: Documents) -> Embeddings:
        return self(input)


class VectorStore:
    """
    Manages a ChromaDB collection for a specific run/agent.
    One store per ForgeAI run, keyed by run_id.
    """

    def __init__(self, run_id: str, persist_dir: Path | None = None) -> None:
        self.run_id = run_id
        self.persist_dir = persist_dir or settings.chroma_path
        self._collection = None
        self._client = None

    def _get_client(self) -> Any:
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        return self._client

    def _get_embedding_fn(self) -> Any:
        # Use FastDeterministicEmbedding for reliable, instant, offline retrieval
        return FastDeterministicEmbedding()

    def _collection_name(self) -> str:
        return f"forge_v2_{self.run_id[:20]}"

    def _get_or_create_collection(self) -> Any:
        if self._collection is None:
            client = self._get_client()
            ef = self._get_embedding_fn()
            collection_name = self._collection_name()
            if ef:
                self._collection = client.get_or_create_collection(
                    name=collection_name,
                    embedding_function=ef,
                    metadata={"hnsw:space": "cosine"},
                )
            else:
                self._collection = client.get_or_create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
        return self._collection

    def index(self, chunks: list[RawDocument]) -> None:
        """Add document chunks to the vector store."""
        collection = self._get_or_create_collection()

        documents = [c.text for c in chunks]
        ids = [f"{self.run_id}_{i}" for i in range(len(chunks))]
        metadatas = [
            {k: str(v) for k, v in c.metadata.items()}  # Chroma needs str values
            for c in chunks
        ]

        # Chroma handles duplicate IDs gracefully with upsert; recreate if dim changed
        batch_size = 100
        try:
            for i in range(0, len(chunks), batch_size):
                collection.upsert(
                    documents=documents[i : i + batch_size],
                    ids=ids[i : i + batch_size],
                    metadatas=metadatas[i : i + batch_size],
                )
        except Exception as exc:
            if "dimension" in str(exc).lower():
                logger.warning("Re-creating collection due to embedding dimension mismatch.")
                self.delete_collection()
                self._collection = None
                collection = self._get_or_create_collection()
                for i in range(0, len(chunks), batch_size):
                    collection.upsert(
                        documents=documents[i : i + batch_size],
                        ids=ids[i : i + batch_size],
                        metadatas=metadatas[i : i + batch_size],
                    )
            else:
                raise

        logger.info("Indexed %d chunks into collection '%s'", len(chunks), collection.name)

    def query(self, query_text: str, k: int | None = None) -> list[dict[str, Any]]:
        """
        Query the vector store and return top-k results.
        Returns list of {text, metadata, score}.
        """
        k = k or settings.forge_retrieval_k
        collection = self._get_or_create_collection()

        results = collection.query(
            query_texts=[query_text],
            n_results=min(k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        docs = results["documents"][0] if results["documents"] else []
        metas = results["metadatas"][0] if results["metadatas"] else []
        dists = results["distances"][0] if results["distances"] else []

        for doc, meta, dist in zip(docs, metas, dists):
            hits.append({
                "text": doc,
                "metadata": meta,
                "score": 1.0 - dist,  # cosine distance → similarity
            })

        return hits

    def delete_collection(self) -> None:
        """Clean up the collection (useful after a run)."""
        try:
            client = self._get_client()
            client.delete_collection(self._collection_name())
        except Exception as exc:
            logger.debug("Could not delete collection: %s", exc)

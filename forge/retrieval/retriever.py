"""
forge/retrieval/retriever.py
-----------------------------
Hybrid retriever: vector similarity + BM25 keyword search.
MMR-style diversity applied to final results.
"""
from __future__ import annotations

import logging
import math
from typing import Any

from forge.retrieval.document_loader import RawDocument
from forge.retrieval.vector_store import VectorStore, tokenize_for_retrieval
from forge.config import settings

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines dense vector search with BM25 sparse retrieval.
    Final results de-duplicated and re-ranked by MMR for diversity.
    """

    def __init__(self, vector_store: VectorStore, chunks: list[RawDocument]) -> None:
        self._vs = vector_store
        self._chunks = chunks
        self._bm25 = None
        self._bm25_corpus: list[str] = [c.text for c in chunks]
        self._init_bm25()

    def _init_bm25(self) -> None:
        try:
            from rank_bm25 import BM25Okapi
            tokenized = [tokenize_for_retrieval(text) or ["_empty_"] for text in self._bm25_corpus]
            self._bm25 = BM25Okapi(tokenized)
            logger.debug("BM25 index built over %d chunks", len(self._chunks))
        except ImportError:
            logger.warning("rank-bm25 not installed; falling back to vector-only retrieval")

    def retrieve(
        self,
        query: str,
        k: int | None = None,
        strategy: str = "hybrid",
    ) -> list[dict[str, Any]]:
        """
        Retrieve top-k relevant chunks.
        strategy: "hybrid" | "vector" | "bm25"
        """
        k = k or settings.forge_retrieval_k

        if strategy == "vector" or self._bm25 is None:
            return self._vs.query(query, k=k)

        # Hybrid: combine vector + BM25 scores
        vector_hits = self._vs.query(query, k=k * 2)
        bm25_hits = self._bm25_search(query, k=k * 2)

        # Merge by text key
        combined: dict[str, dict[str, Any]] = {}
        for hit in vector_hits:
            key = hit["text"][:100]
            combined[key] = {**hit, "vector_score": hit["score"], "bm25_score": 0.0}

        for hit in bm25_hits:
            key = hit["text"][:100]
            if key in combined:
                combined[key]["bm25_score"] = hit["score"]
            else:
                combined[key] = {**hit, "vector_score": 0.0, "bm25_score": hit["score"]}

        # Fuse scores (RRF-style)
        for item in combined.values():
            item["score"] = 0.6 * item["vector_score"] + 0.4 * item["bm25_score"]

        sorted_hits = sorted(combined.values(), key=lambda x: x["score"], reverse=True)
        return self._apply_mmr(sorted_hits, k=k)

    def _bm25_search(self, query: str, k: int) -> list[dict[str, Any]]:
        if self._bm25 is None:
            return []
        query_tokens = tokenize_for_retrieval(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        # Normalise to [0,1]
        max_score = max(scores) if scores.any() else 1.0
        if max_score == 0:
            max_score = 1.0

        indexed = sorted(
            enumerate(scores), key=lambda x: x[1], reverse=True
        )[:k]

        results = []
        for idx, score in indexed:
            if idx < len(self._chunks):
                chunk = self._chunks[idx]
                results.append({
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "score": float(score) / max_score,
                })
        return results

    def _apply_mmr(
        self,
        hits: list[dict[str, Any]],
        k: int,
        lambda_mult: float = 0.8,
    ) -> list[dict[str, Any]]:
        """
        Maximal Marginal Relevance: balance relevance with diversity.
        lambda_mult=1 → pure relevance; lambda_mult=0 → pure diversity.
        """
        if len(hits) <= k:
            return hits

        selected: list[dict[str, Any]] = []
        remaining = list(hits)

        while len(selected) < k and remaining:
            if not selected:
                # First pick: highest relevance
                best = remaining.pop(0)
                selected.append(best)
                continue

            # For each candidate, compute MMR score
            best_score = -math.inf
            best_idx = 0
            for i, candidate in enumerate(remaining):
                rel = candidate["score"]
                # Approximate redundancy as max text overlap with selected
                redundancy = max(
                    _jaccard(candidate["text"], s["text"]) for s in selected
                )
                mmr = lambda_mult * rel - (1 - lambda_mult) * redundancy
                if mmr > best_score:
                    best_score = mmr
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected


def _jaccard(a: str, b: str, ngram: int = 3) -> float:
    """Approximate Jaccard similarity using character n-grams."""
    def ngrams(text: str) -> set[str]:
        return {text[i : i + ngram] for i in range(len(text) - ngram + 1)}

    set_a = ngrams(a.lower())
    set_b = ngrams(b.lower())
    if not set_a or not set_b:
        return 0.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)

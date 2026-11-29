"""
forge/retrieval/chunker.py
--------------------------
Semantic-aware text chunker with configurable size and overlap.
Preserves sentence boundaries to maintain coherence.
"""
from __future__ import annotations

import re
import logging
from forge.retrieval.document_loader import RawDocument
from forge.config import settings

logger = logging.getLogger(__name__)


def chunk_documents(
    docs: list[RawDocument],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[RawDocument]:
    """
    Split raw documents into smaller chunks suitable for embedding.
    Uses sentence-boundary splitting to avoid cutting mid-sentence.
    """
    chunk_size = chunk_size or settings.forge_chunk_size
    chunk_overlap = chunk_overlap or settings.forge_chunk_overlap

    chunks: list[RawDocument] = []
    for doc in docs:
        doc_chunks = _chunk_text(
            doc.text,
            doc.metadata,
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        chunks.extend(doc_chunks)

    logger.info(
        "Chunked %d documents → %d chunks (size=%d, overlap=%d)",
        len(docs),
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences/paragraphs while preserving coherent blocks."""
    # Match sentence boundaries or blank-line paragraph breaks (helpful for bulleted policies)
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _chunk_text(
    text: str,
    metadata: dict,
    chunk_size: int,
    overlap: int,
) -> list[RawDocument]:
    """Chunk a single text into overlapping windows of approximately chunk_size chars."""
    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[RawDocument] = []
    current: list[str] = []
    current_len = 0
    chunk_index = 0

    for sentence in sentences:
        sentence_len = len(sentence)
        if current_len + sentence_len > chunk_size and current:
            # Emit current chunk
            chunk_text = " ".join(current)
            meta = {**metadata, "chunk_index": chunk_index}
            chunks.append(RawDocument(text=chunk_text, metadata=meta))
            chunk_index += 1

            # Apply overlap: keep tail sentences
            overlap_text = ""
            overlap_sents: list[str] = []
            for s in reversed(current):
                if len(overlap_text) + len(s) <= overlap:
                    overlap_sents.insert(0, s)
                    overlap_text += s
                else:
                    break

            current = overlap_sents
            current_len = sum(len(s) for s in current)

        current.append(sentence)
        current_len += sentence_len

    # Emit remaining
    if current:
        chunk_text = " ".join(current)
        meta = {**metadata, "chunk_index": chunk_index}
        chunks.append(RawDocument(text=chunk_text, metadata=meta))

    return chunks

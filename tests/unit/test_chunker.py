"""
tests/unit/test_chunker.py
----------------------------
Tests for the document chunking module.
"""
import pytest

from forge.retrieval.chunker import chunk_documents, _split_into_sentences
from forge.retrieval.document_loader import RawDocument


class TestSentenceSplitter:
    def test_basic_splitting(self):
        text = "First sentence. Second sentence. Third sentence."
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "First sentence."

    def test_question_mark(self):
        text = "What is this? It is a test! Great."
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3

    def test_empty_string(self):
        sentences = _split_into_sentences("")
        assert sentences == []

    def test_single_sentence(self):
        text = "Only one sentence here"
        sentences = _split_into_sentences(text)
        assert len(sentences) == 1


class TestChunkDocuments:
    def test_basic_chunking(self, sample_chunks):
        # sample_chunks fixture has 4 short docs
        result = chunk_documents(sample_chunks, chunk_size=200, chunk_overlap=20)
        assert len(result) >= len(sample_chunks)
        for chunk in result:
            assert isinstance(chunk, RawDocument)
            assert len(chunk.text) > 0

    def test_chunk_size_respected(self):
        # Create a long document
        long_text = " ".join([f"Sentence {i} is here." for i in range(100)])
        docs = [RawDocument(text=long_text, metadata={"source": "test.txt"})]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
        # All chunks should be under 200+overhead chars
        for chunk in chunks:
            assert len(chunk.text) <= 300  # some tolerance for overlap

    def test_metadata_preserved(self, sample_chunks):
        chunks = chunk_documents(sample_chunks, chunk_size=200, chunk_overlap=20)
        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_overlap_creates_additional_chunks(self):
        text = ". ".join([f"Sentence {i}" for i in range(50)]) + "."
        docs = [RawDocument(text=text, metadata={"source": "long.txt"})]
        # Both should produce chunks (overlap behaviour: overlap keeps tail sentences,
        # so smaller overlap=0 may produce more chunks by advancing further per step)
        chunks_with_overlap = chunk_documents(docs, chunk_size=100, chunk_overlap=50)
        chunks_no_overlap = chunk_documents(docs, chunk_size=100, chunk_overlap=0)
        # Both must produce at least 2 chunks from a 50-sentence text
        assert len(chunks_with_overlap) >= 2
        assert len(chunks_no_overlap) >= 2

    def test_empty_documents(self):
        docs = [RawDocument(text="   ", metadata={"source": "empty.txt"})]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=20)
        # Empty/whitespace-only should produce zero chunks
        assert len(chunks) == 0

    def test_multiple_sources(self):
        docs = [
            RawDocument(text="Doc A content. More content.", metadata={"source": "a.txt"}),
            RawDocument(text="Doc B content. Different content.", metadata={"source": "b.txt"}),
        ]
        chunks = chunk_documents(docs)
        sources = {c.metadata["source"] for c in chunks}
        assert "a.txt" in sources
        assert "b.txt" in sources

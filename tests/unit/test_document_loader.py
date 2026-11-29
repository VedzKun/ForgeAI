"""
tests/unit/test_document_loader.py
------------------------------------
Tests for the document loading module.
"""
import pytest
from pathlib import Path

from forge.retrieval.document_loader import load_documents, _load_text, _load_csv


class TestDocumentLoader:
    def test_loads_txt_file(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Hello world. This is a test document.", encoding="utf-8")
        
        docs = load_documents(tmp_path)
        assert len(docs) == 1
        assert "Hello world" in docs[0].text
        assert docs[0].metadata["source"] == "test.txt"

    def test_loads_csv_file(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,price\nitem_a,10\nitem_b,20\n", encoding="utf-8")
        
        docs = load_documents(tmp_path)
        assert len(docs) == 2  # 2 rows
        assert "item_a" in docs[0].text or "item_b" in docs[0].text

    def test_skips_unsupported_formats(self, tmp_path):
        (tmp_path / "file.xlsx").write_bytes(b"fake excel")
        (tmp_path / "file.txt").write_text("Valid text", encoding="utf-8")
        
        docs = load_documents(tmp_path)
        assert all(d.metadata["source"].endswith(".txt") for d in docs)

    def test_raises_on_nonexistent_folder(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_documents(tmp_path / "does_not_exist")

    def test_raises_when_no_documents(self, tmp_path):
        with pytest.raises(ValueError, match="No supported documents"):
            load_documents(tmp_path)

    def test_multiple_file_types(self, tmp_doc_folder):
        docs = load_documents(tmp_doc_folder)
        assert len(docs) >= 1
        sources = [d.metadata["source"] for d in docs]
        assert any("policy" in s for s in sources)

    def test_csv_serialises_rows_as_key_value(self, tmp_path):
        csv_file = tmp_path / "catalogue.csv"
        csv_file.write_text("part,price,supplier\nENG-001,450,MarineSupply\n", encoding="utf-8")
        
        docs = _load_csv(csv_file)
        assert len(docs) == 1
        assert "ENG-001" in docs[0].text
        assert "450" in docs[0].text
        assert "supplier" in docs[0].text.lower() or "MarineSupply" in docs[0].text

    def test_empty_text_file_returns_empty(self, tmp_path):
        txt_file = tmp_path / "empty.txt"
        txt_file.write_text("   ", encoding="utf-8")
        
        docs = _load_text(txt_file)
        assert len(docs) == 0

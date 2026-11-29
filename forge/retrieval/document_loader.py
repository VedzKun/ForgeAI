"""
forge/retrieval/document_loader.py
-----------------------------------
Load documents from PDF, CSV, and TXT files using PyMuPDF and pandas.
Returns a list of plain Document-like dicts: {text, metadata}.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class RawDocument:
    """A single document chunk loaded from disk."""
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return self.metadata.get("source", "unknown")


def load_documents(folder: Path | str) -> list[RawDocument]:
    """
    Load all supported documents from a folder.
    Supported: .pdf, .csv, .txt, .md
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")

    docs: list[RawDocument] = []
    supported = {".pdf", ".csv", ".txt", ".md"}

    for file_path in sorted(folder.rglob("*")):
        if file_path.suffix.lower() not in supported:
            continue
        try:
            loaded = _load_file(file_path)
            docs.extend(loaded)
            logger.info("Loaded %d pages/rows from %s", len(loaded), file_path.name)
        except Exception as exc:
            logger.warning("Could not load %s: %s", file_path.name, exc)

    if not docs:
        raise ValueError(f"No supported documents found in {folder}")

    logger.info("Total raw documents loaded: %d", len(docs))
    return docs


def _load_file(path: Path) -> list[RawDocument]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    elif ext == ".csv":
        return _load_csv(path)
    elif ext in {".txt", ".md"}:
        return _load_text(path)
    return []


def _load_pdf(path: Path) -> list[RawDocument]:
    import fitz  # PyMuPDF

    docs = []
    with fitz.open(str(path)) as doc:
        for page_num, page in enumerate(doc):
            text = page.get_text().strip()
            if len(text) < 20:  # skip nearly-blank pages
                continue
            docs.append(
                RawDocument(
                    text=text,
                    metadata={
                        "source": path.name,
                        "source_path": str(path),
                        "page": page_num + 1,
                        "file_type": "pdf",
                    },
                )
            )
    return docs


def _load_csv(path: Path) -> list[RawDocument]:
    import pandas as pd

    df = pd.read_csv(path, dtype=str).fillna("")
    docs = []
    # Serialise each row as "Column: value | Column: value" for retrieval
    for idx, row in df.iterrows():
        row_text = " | ".join(f"{col}: {val}" for col, val in row.items() if val)
        if row_text.strip():
            docs.append(
                RawDocument(
                    text=row_text,
                    metadata={
                        "source": path.name,
                        "source_path": str(path),
                        "row": int(str(idx)),
                        "file_type": "csv",
                        "columns": list(df.columns),
                    },
                )
            )
    return docs


def _load_text(path: Path) -> list[RawDocument]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        RawDocument(
            text=text,
            metadata={
                "source": path.name,
                "source_path": str(path),
                "file_type": path.suffix.lstrip("."),
            },
        )
    ]

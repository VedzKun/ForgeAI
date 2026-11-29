"""
tests/unit/test_retrieval_quality.py
------------------------------------
Verify retrieval normalization, hybrid ranking, and optimizer config tuning.
"""
import json
from unittest.mock import MagicMock

from forge.models import AgentDefinition, OutputContract, RetrievalConfig
from forge.retrieval.document_loader import RawDocument
from forge.retrieval.retriever import HybridRetriever
from forge.retrieval.vector_store import VectorStore, tokenize_for_retrieval
from forge.stages.generator import AgentGenerator
from forge.tools.registry import ToolRegistry


def test_tokenize_for_retrieval_strips_punctuation_and_stopwords():
    tokens = tokenize_for_retrieval("How many annual leave days are allowed?")
    assert "leave" in tokens
    assert "annual" in tokens
    assert "days" in tokens
    assert "allowed" in tokens
    assert "how" not in tokens
    assert "are" not in tokens
    assert "allowed?" not in tokens


def test_hybrid_retriever_handles_punctuation_and_inflections(tmp_path):
    chunks = [
        RawDocument(
            text="Expenses: Staff may claim reimbursement for train tickets up to 50 pounds.",
            metadata={"source": "expenses.txt", "chunk_index": "0"},
        ),
        RawDocument(
            text="Annual leave: Shore employees receive 25 days paid leave per year.",
            metadata={"source": "leave.txt", "chunk_index": "0"},
        ),
        RawDocument(
            text="Dress code: Business casual applies Monday through Thursday.",
            metadata={"source": "conduct.txt", "chunk_index": "0"},
        ),
    ]
    vs = VectorStore(run_id="test_quality", persist_dir=tmp_path)
    vs.index(chunks)
    retriever = HybridRetriever(vs, chunks)

    hits = retriever.retrieve("How do I get reimbursed for rail expenses?", k=1, strategy="hybrid")
    assert len(hits) == 1
    assert hits[0]["metadata"]["source"] == "expenses.txt"

    leave_hits = retriever.retrieve("How many annual leave days?", k=1, strategy="hybrid")
    assert leave_hits[0]["metadata"]["source"] == "leave.txt"


def test_apply_targeted_fix_tunes_retrieval_on_retrieval_miss():
    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(
        content=json.dumps({
            "updated_system_prompt": "Cite all numbers from all chunks.",
            "change_description": "Clarified synthesis of secondary chunks",
            "change_rationale": "Fixes omitted policy figures",
        })
    )
    gen = AgentGenerator(mock_llm, ToolRegistry())
    agent = AgentDefinition(
        name="hr-bot",
        description="HR bot",
        system_prompt="Be helpful.",
        retrieval_config=RetrievalConfig(top_k=4, strategy="vector"),
        output_contract=OutputContract(max_response_tokens=300),
    )

    updated, desc, _ = gen.apply_targeted_fix(
        agent, "retrieval_miss", ["c1 (Q: Maternity leave?): missed 52-week cap"], iteration=1
    )
    assert updated.retrieval_config.top_k == 6
    assert updated.retrieval_config.strategy == "hybrid"
    assert "top_k -> 6" in desc

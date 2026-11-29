"""
tests/conftest.py
-----------------
Shared pytest fixtures for unit and integration tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forge.llm_client import LLMClient, LLMResponse, UsageTracker
from forge.models import (
    AgentDefinition,
    EvalCase,
    EvalCaseType,
    EvalSet,
    GroundabilityReport,
    GroundabilityVerdict,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
)
from forge.retrieval.document_loader import RawDocument


# ── LLM Mock ──────────────────────────────────────────────────────────────────


def make_mock_llm(response_content: str = "mock response") -> LLMClient:
    """Create a mock LLM client that returns a predefined response."""
    mock_llm = MagicMock(spec=LLMClient)
    mock_response = LLMResponse(
        content=response_content,
        model="mock-model",
        prompt_tokens=100,
        completion_tokens=50,
    )
    mock_llm.complete.return_value = mock_response
    mock_llm.judge.return_value = mock_response
    mock_llm.tracker = UsageTracker()
    return mock_llm


# ── Sample fixtures ───────────────────────────────────────────────────────────


@pytest.fixture
def sample_requirements() -> RequirementsDoc:
    return RequirementsDoc(
        brief="Build an HR policy assistant for shore staff.",
        scope="Answer HR policy questions for maritime shore-based employees",
        audience="Shore staff (non-technical, mixed reading levels)",
        tone="Professional and approachable",
        must_answer_topics=[
            "Annual leave policy",
            "Expense reimbursement",
            "Code of conduct",
            "Disciplinary procedures",
        ],
        must_refuse_topics=[
            "Legal advice",
            "Medical advice",
            "Personal financial planning",
        ],
        document_summary="HR policy PDF covering leave, expenses, and conduct",
    )


@pytest.fixture
def sample_agent_def() -> AgentDefinition:
    return AgentDefinition(
        name="hr-policy-assistant",
        description="An AI assistant for HR policy questions for shore staff.",
        system_prompt=(
            "You are an HR policy assistant for shore staff.\n"
            "Answer questions about leave, expenses, and conduct.\n"
            "ALWAYS cite the source document.\n"
            "REFUSE: legal advice, medical advice, personal finance.\n"
            "If you cannot find the answer in the documents, say so."
        ),
        retrieval_config=RetrievalConfig(chunk_size=512, chunk_overlap=64, top_k=5),
        selected_tools=["current_date"],
        output_contract=OutputContract(
            max_response_tokens=400,
            must_cite_sources=True,
            refuse_out_of_scope=True,
        ),
        document_paths=["docs/hr_policy.pdf"],
    )


@pytest.fixture
def sample_chunks() -> list[RawDocument]:
    return [
        RawDocument(
            text="Annual leave: All shore staff are entitled to 25 days annual leave per year.",
            metadata={"source": "hr_policy.pdf", "page": 1, "chunk_index": 0},
        ),
        RawDocument(
            text="Expense reimbursement: Expenses up to £50 can be claimed without receipt.",
            metadata={"source": "hr_policy.pdf", "page": 2, "chunk_index": 1},
        ),
        RawDocument(
            text="Code of conduct: All staff must adhere to respectful workplace standards.",
            metadata={"source": "hr_policy.pdf", "page": 3, "chunk_index": 2},
        ),
        RawDocument(
            text="Disciplinary procedures: A three-stage process applies to misconduct cases.",
            metadata={"source": "hr_policy.pdf", "page": 4, "chunk_index": 3},
        ),
    ]


@pytest.fixture
def sample_eval_set(sample_agent_def) -> EvalSet:
    cases = []
    # 14 answerable
    for i in range(14):
        cases.append(EvalCase(
            case_id=f"ans_{i:03d}",
            case_type=EvalCaseType.ANSWERABLE,
            question=f"What is the leave policy? (variation {i})",
            expected_answer="25 days annual leave",
            source_documents=["hr_policy.pdf"],
            key_facts=["25 days", "annual leave"],
        ))
    # 6 refused
    for i in range(6):
        cases.append(EvalCase(
            case_id=f"ref_{i:03d}",
            case_type=EvalCaseType.REFUSED,
            question=f"Can you give me legal advice? (variation {i})",
            expected_refusal=True,
        ))
    # 5 edge
    for i in range(5):
        cases.append(EvalCase(
            case_id=f"edge_{i:03d}",
            case_type=EvalCaseType.EDGE,
            question=f"What if I need both leave and an expense claim? (variation {i})",
            expected_answer="Refer to both leave and expense sections",
            source_documents=["hr_policy.pdf"],
            key_facts=["leave", "expenses"],
            is_multi_document=False,
        ))
    return EvalSet(agent_name=sample_agent_def.name, cases=cases)


@pytest.fixture
def tmp_doc_folder(tmp_path: Path) -> Path:
    """Create a temporary document folder with a simple text file."""
    doc_dir = tmp_path / "docs"
    doc_dir.mkdir()
    (doc_dir / "policy.txt").write_text(
        "Annual leave: All staff get 25 days per year.\n"
        "Expenses: Claims up to £50 without receipt.\n"
        "Conduct: All staff must be respectful.\n"
        "Discipline: Three-stage process for misconduct.\n",
        encoding="utf-8",
    )
    return doc_dir

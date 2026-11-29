"""
tests/unit/test_agent_runner.py
--------------------------------
Unit tests for the generic AgentRunner (Stage 8 Runnable Product).
"""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from forge.models import (
    AgentDefinition,
    OutputContract,
    RetrievalConfig,
)
from forge.runner.agent_runner import AgentRunner


@pytest.fixture
def mock_agent_runner(tmp_path: Path):
    doc = tmp_path / "sample_policy.txt"
    doc.write_text("Leave policy: Staff get 25 days annual leave.", encoding="utf-8")

    agent_def = AgentDefinition(
        name="test-runner-agent",
        description="Testing AgentRunner",
        system_prompt="You are a test policy assistant. Answer with citations.",
        retrieval_config=RetrievalConfig(chunk_size=256, chunk_overlap=32, top_k=3),
        selected_tools=["calculator", "current_date"],
        output_contract=OutputContract(max_response_tokens=200, must_cite_sources=True),
        document_paths=[str(doc)],
    )

    mock_llm = MagicMock()
    mock_llm.complete.return_value = MagicMock(content="You get 25 days annual leave. (Source: sample_policy.txt)")

    runner = AgentRunner(agent_def, run_id="test-run", llm_client=mock_llm)
    runner.initialize()
    return runner


def test_agent_runner_initialization(mock_agent_runner):
    assert mock_agent_runner._def.name == "test-runner-agent"
    assert mock_agent_runner._retriever is not None
    assert "calculator" in mock_agent_runner._def.selected_tools


def test_agent_runner_chat(mock_agent_runner):
    answer = mock_agent_runner.chat("How many days of leave do I receive?")
    assert "25 days" in answer
    assert len(mock_agent_runner._conversation_history) == 2
    assert mock_agent_runner._conversation_history[0]["role"] == "user"
    assert mock_agent_runner._conversation_history[1]["role"] == "assistant"


def test_agent_runner_callable(mock_agent_runner):
    answer = mock_agent_runner("How many days of leave do I receive?")
    assert "25 days" in answer


def test_agent_runner_reset_conversation(mock_agent_runner):
    mock_agent_runner.chat("Question 1")
    assert len(mock_agent_runner._conversation_history) > 0
    mock_agent_runner.reset_conversation()
    assert len(mock_agent_runner._conversation_history) == 0


def test_agent_runner_tool_execution(mock_agent_runner):
    # Query triggering calculator
    tool_res = mock_agent_runner._run_tools("Calculate 50 + 25")
    assert "calculator" in tool_res
    assert "75" in tool_res

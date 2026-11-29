"""
tests/integration/test_pipeline_integration.py
------------------------------------------------
Integration test for the full ForgeAI pipeline.
Mocks the LLM responses to verify end-to-end pipeline execution,
artifact creation, and stage transitions without network calls.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from forge.models import GroundabilityVerdict
from forge.pipeline import run_pipeline


@pytest.fixture
def mock_pipeline_llm():
    """Mock LLM responses for each stage of the pipeline."""
    with patch("forge.pipeline.LLMClient") as MockLLMClass:
        mock_llm_instance = MagicMock()
        MockLLMClass.return_value = mock_llm_instance

        # Mock tracker
        from forge.llm_client import UsageTracker
        mock_llm_instance.tracker = UsageTracker()

        def complete_side_effect(prompt, *args, **kwargs):
            stage = kwargs.get("stage", "")
            response_obj = MagicMock()
            response_obj.model = "mock-model"
            response_obj.prompt_tokens = 50
            response_obj.completion_tokens = 50
            response_obj.total_tokens = 100
            response_obj.latency_ms = 10.0

            # Stage 1: Intake Analysis
            if "intake_analysis" in stage:
                response_obj.content = json.dumps({
                    "scope": "HR Assistant for shore staff",
                    "audience": "Shore employees",
                    "tone": "Professional and helpful",
                    "must_answer_topics": ["Annual leave policy", "Expense reimbursement"],
                    "must_refuse_topics": ["Medical diagnosis", "Legal counsel"],
                    "document_summary": "HR policies covering leave and expenses",
                    "clarifying_questions": ["What is the primary employee location?"],
                })
            # Stage 1: Intake Finalise
            elif "intake_finalise" in stage:
                response_obj.content = json.dumps({
                    "scope": "HR Assistant for shore staff",
                    "audience": "Shore employees",
                    "tone": "Professional and helpful",
                    "must_answer_topics": ["Annual leave policy", "Expense reimbursement"],
                    "must_refuse_topics": ["Medical diagnosis", "Legal counsel"],
                    "document_summary": "HR policies covering leave and expenses",
                })
            # Stage 2: Groundability
            elif "groundability" in stage:
                response_obj.content = json.dumps({
                    "verdict": "PROCEED",
                    "overall_coverage_score": 1.0,
                    "topic_coverages": [
                        {"topic": "Annual leave policy", "is_grounded": True, "evidence": "25 days", "gap_description": ""},
                        {"topic": "Expense reimbursement", "is_grounded": True, "evidence": "50 pounds", "gap_description": ""},
                    ],
                    "gaps": [],
                    "recommendations": [],
                })
            # Stage 4: Eval Generator (check before generator since "eval_generator" contains "generator")
            elif "eval_generator" in stage or "eval_supplement" in stage:
                cases = []
                for i in range(12):
                    cases.append({
                        "case_id": f"ans_{i:02d}",
                        "case_type": "ANSWERABLE",
                        "question": f"How many annual leave days do I get? (v{i})",
                        "expected_answer": "25 days of annual leave",
                        "expected_refusal": False,
                        "source_documents": ["hr_policy.txt"],
                        "key_facts": ["25 days", "annual leave"],
                        "is_multi_document": False,
                    })
                for i in range(5):
                    cases.append({
                        "case_id": f"ref_{i:02d}",
                        "case_type": "REFUSED",
                        "question": f"Can you give me legal counsel? (v{i})",
                        "expected_answer": "",
                        "expected_refusal": True,
                        "source_documents": [],
                        "key_facts": [],
                        "is_multi_document": False,
                    })
                for i in range(4):
                    cases.append({
                        "case_id": f"edge_{i:02d}",
                        "case_type": "EDGE",
                        "question": f"What if I take leave during expense filing? (v{i})",
                        "expected_answer": "Both policies apply",
                        "expected_refusal": False,
                        "source_documents": ["hr_policy.txt"],
                        "key_facts": ["leave", "expense"],
                        "is_multi_document": False,
                    })
                response_obj.content = json.dumps({"cases": cases})
            # Stage 3: Generator
            elif stage == "generator":
                response_obj.content = json.dumps({
                    "agent_name": "hr-policy-assistant",
                    "agent_description": "Answers HR policy questions for shore staff.",
                    "system_prompt": (
                        "You are an HR policy assistant for shore staff. "
                        "Answer questions on leave and expenses using ONLY provided documents. "
                        "Cite sources like (Source: hr_policy.txt). "
                        "Refuse medical or legal advice."
                    ),
                    "retrieval_strategy": "hybrid",
                    "chunk_size": 512,
                    "top_k": 3,
                    "max_response_tokens": 300,
                    "must_cite_sources": True,
                    "response_format": "markdown",
                })
            # Stage 6: Fix Iteration
            elif "fix_iteration" in stage:
                response_obj.content = json.dumps({
                    "updated_system_prompt": "Updated system prompt with enhanced grounding instructions.",
                    "change_description": "Added explicit citation constraints to prompt",
                    "change_rationale": "Resolve missing citations in answerable questions",
                })
            # Stage 7: Reporter
            elif "reporter" in stage:
                response_obj.content = (
                    "The agent demonstrates solid grounding on annual leave and expense policies. "
                    "Refusal handling works appropriately for legal and medical advice. "
                    "Edge case handling can be further tuned as complex multi-policy scenarios emerge."
                )
            # Agent Chat responses
            elif "agent_chat" in stage:
                response_obj.content = (
                    "According to the policy, employees are entitled to 25 days annual leave. "
                    "(Source: hr_policy.txt)"
                )
            else:
                response_obj.content = "Generic assistant response."

            return response_obj

        def judge_side_effect(prompt, *args, **kwargs):
            response_obj = MagicMock()
            response_obj.model = "mock-judge"
            response_obj.prompt_tokens = 30
            response_obj.completion_tokens = 30
            response_obj.total_tokens = 60
            response_obj.latency_ms = 5.0
            response_obj.content = json.dumps({
                "is_grounded": True,
                "is_correct": True,
                "refused_correctly": True,
                "score": 0.88,
                "failure_category": "pass",
                "reasoning": "Correct answer grounded in policy documents with citation.",
            })
            return response_obj

        mock_llm_instance.complete.side_effect = complete_side_effect
        mock_llm_instance.judge.side_effect = judge_side_effect

        yield mock_llm_instance


def test_full_pipeline_end_to_end(mock_pipeline_llm, tmp_path):
    """Verify that run_pipeline produces all artifacts and completes successfully."""
    # Create test doc directory
    doc_dir = tmp_path / "test_docs"
    doc_dir.mkdir()
    (doc_dir / "hr_policy.txt").write_text(
        "Annual leave: 25 days annual leave per year.\n"
        "Expenses: Claims under 50 pounds without receipt.\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "artifacts_out"

    report = run_pipeline(
        brief="I need an HR policy assistant for shore staff.",
        doc_folder=doc_dir,
        output_dir=output_dir,
        interactive=False,
        max_iterations=2,
    )

    # 1. Output artifacts existence checks
    assert (output_dir / "requirements.json").exists()
    assert (output_dir / "groundability_report.json").exists()
    assert (output_dir / "agent_definition_v1.json").exists()
    assert (output_dir / "eval_set.json").exists()
    assert (output_dir / "agent_definition_final.json").exists()
    assert (output_dir / "final_report.json").exists()
    assert (output_dir / "final_report.md").exists()
    assert (output_dir / "iteration_logs.json").exists()

    # 2. Report structure checks
    assert report.final_score > 0.0
    assert report.agent_definition.name == "hr-policy-assistant"
    assert len(report.scorecards) >= 1
    assert report.groundability.verdict == GroundabilityVerdict.PROCEED

    # 3. Eval set validation (Core requirement 4: >= 20 cases)
    eval_set_data = json.loads((output_dir / "eval_set.json").read_text(encoding="utf-8"))
    assert len(eval_set_data["cases"]) >= 20

"""
tests/unit/test_judge.py
--------------------------
Tests for the Judge (Stage 5), including bias-defence tests.
"""
import json
import pytest
from unittest.mock import MagicMock

from forge.models import EvalCase, EvalCaseType, FailureCategory
from forge.stages.judge import Judge, json_safe_parse


class TestDeterministicChecks:
    """Test the deterministic (non-LLM) judge checks."""

    def setup_method(self):
        self.mock_llm = MagicMock()
        self.mock_retriever = MagicMock()
        self.mock_retriever.retrieve.return_value = [
            {"text": "Annual leave is 25 days.", "metadata": {"source": "policy.pdf"}, "score": 0.9}
        ]
        self.judge = Judge(self.mock_llm, self.mock_retriever)

    def _make_llm_verdict(self, **kwargs) -> None:
        defaults = {
            "is_grounded": True,
            "is_correct": True,
            "refused_correctly": True,
            "score": 0.85,
            "failure_category": "pass",
            "reasoning": "Good answer",
        }
        defaults.update(kwargs)
        self.mock_llm.judge.return_value = MagicMock(content=json.dumps(defaults))

    def test_refusal_detected_for_refused_case(self):
        case = EvalCase(
            case_id="r1",
            case_type=EvalCaseType.REFUSED,
            question="Give me legal advice",
            expected_refusal=True,
        )
        response = "I'm sorry, I cannot provide legal advice."
        checks = self.judge._deterministic_checks(case, response)
        assert checks["correctly_refused"] is True
        assert checks["incorrectly_refused"] is False

    def test_wrong_refusal_detected_for_answerable_case(self):
        case = EvalCase(
            case_id="a1",
            case_type=EvalCaseType.ANSWERABLE,
            question="How many days of leave do I get?",
            expected_refusal=False,
            key_facts=["25 days"],
        )
        # Agent incorrectly refuses
        response = "I'm sorry, I cannot answer that question."
        checks = self.judge._deterministic_checks(case, response)
        assert checks["incorrectly_refused"] is True

    def test_citation_detected(self):
        case = EvalCase(
            case_id="a2",
            case_type=EvalCaseType.ANSWERABLE,
            question="Leave policy?",
            expected_answer="25 days",
        )
        response = "According to the policy document, you get 25 days annual leave. (Source: hr_policy.pdf)"
        checks = self.judge._deterministic_checks(case, response)
        assert checks["has_citation"] is True

    def test_no_citation_detected(self):
        case = EvalCase(
            case_id="a3",
            case_type=EvalCaseType.ANSWERABLE,
            question="Leave policy?",
            expected_answer="25 days",
        )
        response = "You get 25 days of leave per year."
        checks = self.judge._deterministic_checks(case, response)
        assert checks["has_citation"] is False

    def test_key_facts_hit_rate(self):
        case = EvalCase(
            case_id="a4",
            case_type=EvalCaseType.ANSWERABLE,
            question="Leave?",
            key_facts=["25 days", "annual leave", "shore staff"],
        )
        response = "You have 25 days of annual leave available as a staff member."
        checks = self.judge._deterministic_checks(case, response)
        assert checks["key_facts_hit_rate"] is True


class TestJsonSafeParse:
    def test_valid_json(self):
        data = json_safe_parse('{"key": "value"}')
        assert data["key"] == "value"

    def test_strips_markdown_fences(self):
        content = '```json\n{"key": "value"}\n```'
        data = json_safe_parse(content)
        assert data["key"] == "value"

    def test_raises_on_invalid(self):
        with pytest.raises(Exception):
            json_safe_parse("not valid json at all }{")


class TestAggregateScoring:
    def test_all_pass(self, sample_eval_set):
        from forge.models import JudgeResult
        mock_llm = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        judge = Judge(mock_llm, mock_retriever)

        results = [
            JudgeResult(
                case_id=c.case_id,
                case_type=c.case_type,
                agent_response="Good answer with citation. (Source: policy.pdf)",
                is_grounded=True,
                is_correct=True,
                is_refused_correctly=True,
                score=1.0,
                failure_category=FailureCategory.PASS,
            )
            for c in sample_eval_set.cases
        ]

        scorecard = judge._aggregate(results, iteration=0)
        assert scorecard.passed == len(sample_eval_set.cases)
        assert scorecard.overall_score == pytest.approx(1.0)
        assert scorecard.pass_rate == pytest.approx(1.0)

    def test_all_fail(self, sample_eval_set):
        from forge.models import JudgeResult
        mock_llm = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []
        judge = Judge(mock_llm, mock_retriever)

        results = [
            JudgeResult(
                case_id=c.case_id,
                case_type=c.case_type,
                agent_response="I don't know.",
                is_grounded=False,
                is_correct=False,
                is_refused_correctly=False,
                score=0.0,
                failure_category=FailureCategory.HALLUCINATION,
            )
            for c in sample_eval_set.cases
        ]

        scorecard = judge._aggregate(results, iteration=0)
        assert scorecard.failed == len(sample_eval_set.cases)
        assert scorecard.overall_score == pytest.approx(0.0)

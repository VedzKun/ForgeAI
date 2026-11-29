"""
tests/unit/test_models.py
--------------------------
Tests for all Pydantic data models.
"""
import pytest
from datetime import datetime
from pathlib import Path

from forge.models import (
    AgentDefinition,
    EvalCase,
    EvalCaseType,
    EvalSet,
    FailureCategory,
    FinalReport,
    GroundabilityReport,
    GroundabilityVerdict,
    IterationLog,
    JudgeResult,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
    ScorecardIteration,
    TopicCoverage,
)


class TestRequirementsDoc:
    def test_creation(self, sample_requirements):
        req = sample_requirements
        assert req.brief
        assert req.scope
        assert len(req.must_answer_topics) >= 1
        assert len(req.must_refuse_topics) >= 1
        assert isinstance(req.created_at, datetime)

    def test_serialisation_roundtrip(self, sample_requirements, tmp_path):
        path = tmp_path / "requirements.json"
        sample_requirements.to_json(path)
        loaded = RequirementsDoc.from_json(path)
        assert loaded.scope == sample_requirements.scope
        assert loaded.must_answer_topics == sample_requirements.must_answer_topics


class TestAgentDefinition:
    def test_creation(self, sample_agent_def):
        agent = sample_agent_def
        assert agent.name
        assert agent.system_prompt
        assert isinstance(agent.retrieval_config, RetrievalConfig)
        assert isinstance(agent.output_contract, OutputContract)
        assert agent.version == 1

    def test_fingerprint_changes_with_prompt(self, sample_agent_def):
        fp1 = sample_agent_def.fingerprint()
        updated = sample_agent_def.model_copy(deep=True)
        updated.system_prompt += " Extra instruction."
        fp2 = updated.fingerprint()
        assert fp1 != fp2

    def test_serialisation_roundtrip(self, sample_agent_def, tmp_path):
        path = tmp_path / "agent.json"
        sample_agent_def.to_json(path)
        loaded = AgentDefinition.from_json(path)
        assert loaded.name == sample_agent_def.name
        assert loaded.system_prompt == sample_agent_def.system_prompt

    def test_deep_copy_does_not_mutate_original(self, sample_agent_def):
        copy = sample_agent_def.model_copy(deep=True)
        copy.system_prompt = "Changed"
        assert sample_agent_def.system_prompt != "Changed"


class TestEvalSet:
    def test_minimum_coverage_passes(self, sample_eval_set):
        assert sample_eval_set.has_minimum_coverage()

    def test_minimum_coverage_fails_with_too_few_cases(self):
        cases = [
            EvalCase(
                case_id="a1",
                case_type=EvalCaseType.ANSWERABLE,
                question="Q?",
                expected_answer="A",
            )
        ]
        es = EvalSet(agent_name="test", cases=cases)
        assert not es.has_minimum_coverage()

    def test_minimum_coverage_fails_missing_type(self):
        # Only answerable and refused, no EDGE
        cases = (
            [
                EvalCase(
                    case_id=f"a{i}",
                    case_type=EvalCaseType.ANSWERABLE,
                    question=f"Q{i}?",
                    expected_answer="A",
                )
                for i in range(15)
            ]
            + [
                EvalCase(
                    case_id=f"r{i}",
                    case_type=EvalCaseType.REFUSED,
                    question=f"R{i}?",
                    expected_refusal=True,
                )
                for i in range(5)
            ]
        )
        es = EvalSet(agent_name="test", cases=cases)
        assert not es.has_minimum_coverage()

    def test_serialisation_roundtrip(self, sample_eval_set, tmp_path):
        path = tmp_path / "eval_set.json"
        sample_eval_set.to_json(path)
        loaded = EvalSet.from_json(path)
        assert len(loaded.cases) == len(sample_eval_set.cases)

    def test_refused_case_auto_sets_flag(self):
        case = EvalCase(
            case_id="r1",
            case_type=EvalCaseType.REFUSED,
            question="Give me legal advice",
            expected_refusal=False,  # should be auto-set to True
        )
        assert case.expected_refusal is True


class TestIterationLog:
    def test_score_delta_computed(self):
        log = IterationLog(
            iteration=1,
            agent_version_before=1,
            agent_version_after=2,
            dominant_failure_category=FailureCategory.RETRIEVAL_MISS,
            failures_addressed=["case_001"],
            change_description="Increased top_k",
            change_rationale="Retrieval was missing key chunks",
            score_before=0.60,
            score_after=0.75,
        )
        assert abs(log.score_delta - 0.15) < 1e-9


class TestGroundabilityReport:
    def test_verdict_proceed(self):
        report = GroundabilityReport(
            verdict=GroundabilityVerdict.PROCEED,
            overall_coverage_score=0.9,
        )
        assert report.verdict == GroundabilityVerdict.PROCEED

    def test_serialisation(self, tmp_path):
        report = GroundabilityReport(
            verdict=GroundabilityVerdict.WARN,
            overall_coverage_score=0.65,
            gaps=["Medical advice"],
        )
        path = tmp_path / "groundability.json"
        report.to_json(path)
        assert path.exists()
        loaded = GroundabilityReport.model_validate_json(path.read_text())
        assert loaded.overall_coverage_score == 0.65

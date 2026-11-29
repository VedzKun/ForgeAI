"""
tests/unit/test_groundability.py
----------------------------------
Tests for the Groundability Guard (Stage 2).
"""
import json
import pytest
from unittest.mock import MagicMock

from forge.models import GroundabilityVerdict
from forge.stages.groundability import GroundabilityGuard, THRESHOLD_PROCEED, THRESHOLD_WARN


class TestGroundabilityGuard:
    def setup_method(self):
        self.mock_llm = MagicMock()

    def _make_guard_response(self, topic_coverages: list[dict]) -> str:
        grounded = sum(1 for t in topic_coverages if t["is_grounded"])
        score = grounded / len(topic_coverages) if topic_coverages else 0.0
        gaps = [t["topic"] for t in topic_coverages if not t["is_grounded"]]
        return json.dumps({
            "verdict": "PROCEED" if score >= THRESHOLD_PROCEED else "WARN" if score >= THRESHOLD_WARN else "ABORT",
            "overall_coverage_score": score,
            "topic_coverages": topic_coverages,
            "gaps": gaps,
            "recommendations": [f"Add docs covering: {g}" for g in gaps],
        })

    def test_all_topics_grounded_returns_proceed(self, sample_requirements, sample_chunks):
        topics = sample_requirements.must_answer_topics
        response_json = self._make_guard_response([
            {"topic": t, "is_grounded": True, "evidence": "Found in docs", "gap_description": ""}
            for t in topics
        ])
        self.mock_llm.complete.return_value = MagicMock(content=response_json)

        guard = GroundabilityGuard(self.mock_llm)
        report = guard.check(sample_requirements, sample_chunks)

        assert report.verdict == GroundabilityVerdict.PROCEED
        assert report.overall_coverage_score >= THRESHOLD_PROCEED
        assert len(report.gaps) == 0

    def test_partial_coverage_returns_warn(self, sample_requirements, sample_chunks):
        topics = sample_requirements.must_answer_topics
        # Half grounded
        half = len(topics) // 2
        coverages = (
            [{"topic": t, "is_grounded": True, "evidence": "ok", "gap_description": ""} for t in topics[:half]]
            + [{"topic": t, "is_grounded": False, "evidence": "", "gap_description": "Missing"} for t in topics[half:]]
        )
        response_json = self._make_guard_response(coverages)
        self.mock_llm.complete.return_value = MagicMock(content=response_json)

        guard = GroundabilityGuard(self.mock_llm)
        report = guard.check(sample_requirements, sample_chunks)

        assert report.verdict in (GroundabilityVerdict.WARN, GroundabilityVerdict.ABORT)

    def test_no_coverage_returns_abort(self, sample_requirements, sample_chunks):
        topics = sample_requirements.must_answer_topics
        response_json = self._make_guard_response([
            {"topic": t, "is_grounded": False, "evidence": "", "gap_description": "Not found"}
            for t in topics
        ])
        self.mock_llm.complete.return_value = MagicMock(content=response_json)

        guard = GroundabilityGuard(self.mock_llm)
        report = guard.check(sample_requirements, sample_chunks)

        assert report.verdict == GroundabilityVerdict.ABORT
        assert report.overall_coverage_score < THRESHOLD_WARN

    def test_malformed_json_returns_fallback(self, sample_requirements, sample_chunks):
        self.mock_llm.complete.return_value = MagicMock(content="not valid json }{")

        guard = GroundabilityGuard(self.mock_llm)
        report = guard.check(sample_requirements, sample_chunks)

        # Fallback should return WARN, not raise
        assert report.verdict == GroundabilityVerdict.WARN
        assert 0.0 <= report.overall_coverage_score <= 1.0

    def test_verdict_deterministically_computed_from_score(self, sample_requirements, sample_chunks):
        """The verdict must be computed from actual topic coverage, not LLM's claimed verdict."""
        # LLM says PROCEED but all topics are ungrounded
        topics = sample_requirements.must_answer_topics
        response_json = json.dumps({
            "verdict": "PROCEED",  # LLM lies!
            "overall_coverage_score": 0.95,  # LLM lies!
            "topic_coverages": [
                {"topic": t, "is_grounded": False, "evidence": "", "gap_description": "Missing"}
                for t in topics
            ],
            "gaps": [t for t in topics],
            "recommendations": [],
        })
        self.mock_llm.complete.return_value = MagicMock(content=response_json)

        guard = GroundabilityGuard(self.mock_llm)
        report = guard.check(sample_requirements, sample_chunks)

        # Must NOT trust LLM's self-claimed verdict; must recompute from coverages
        assert report.verdict == GroundabilityVerdict.ABORT
        assert report.overall_coverage_score == 0.0

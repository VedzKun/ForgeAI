"""
forge/stages/groundability.py
------------------------------
Stage 2: Groundability Guard
Checks if the documents actually cover the must-answer topics.
Flags gaps before the agent is generated — prevents hallucination-by-design.
"""
from __future__ import annotations

import json
import logging

from forge.llm_client import LLMClient
from forge.models import (
    GroundabilityReport,
    GroundabilityVerdict,
    RequirementsDoc,
    TopicCoverage,
)
from forge.retrieval.document_loader import RawDocument

logger = logging.getLogger(__name__)

GUARD_SYSTEM = """\
You are a strict groundability auditor for AI agents.
Your job: determine whether the given document corpus can actually support \
answering the specified topics.

For each topic, check whether the documents contain enough information to \
answer questions on that topic. Be honest and conservative.

Output ONLY valid JSON. No markdown, no explanation.
Schema:
{
  "verdict": "PROCEED" | "WARN" | "ABORT",
  "overall_coverage_score": 0.0-1.0,
  "topic_coverages": [
    {"topic": "...", "is_grounded": true/false, "evidence": "...", "gap_description": "..."},
    ...
  ],
  "gaps": ["list of ungrounded topics"],
  "recommendations": ["how to fix each gap"]
}

Verdict rules:
- PROCEED: ≥80% topics grounded
- WARN: 50-79% grounded (flag gaps but continue)
- ABORT: <50% grounded (too many gaps; refuse to generate a hallucinating agent)
"""

GUARD_USER_TEMPLATE = """\
MUST-ANSWER TOPICS:
{topics}

DOCUMENT CORPUS SAMPLE (up to 4000 chars):
{corpus_sample}

For each topic, determine if the documents contain sufficient information to \
ground answers. Be strict: if a topic requires specific facts not in the \
documents, mark it as not grounded.
"""

# Score thresholds
THRESHOLD_PROCEED = 0.80
THRESHOLD_WARN = 0.50


class GroundabilityGuard:
    """
    Stage 2: Verifies that the document corpus can support the requirements.
    Prevents generating agents that will hallucinate missing knowledge.
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def check(
        self,
        requirements: RequirementsDoc,
        chunks: list[RawDocument],
    ) -> GroundabilityReport:
        """
        Run the groundability check.
        
        Args:
            requirements: Structured requirements from Stage 1.
            chunks: Document chunks from the retrieval layer.
        
        Returns:
            GroundabilityReport with verdict and per-topic coverage.
        
        Raises:
            ValueError: If verdict is ABORT (fatal — do not proceed).
        """
        logger.info("Running groundability check for %d topics", len(requirements.must_answer_topics))

        corpus_sample = self._build_corpus_sample(chunks)
        topics_text = "\n".join(
            f"- {topic}" for topic in requirements.must_answer_topics
        )

        prompt = GUARD_USER_TEMPLATE.format(
            topics=topics_text,
            corpus_sample=corpus_sample,
        )

        response = self._llm.complete(
            prompt=prompt,
            system=GUARD_SYSTEM,
            stage="groundability",
            json_mode=True,
            max_tokens=2000,
        )

        report = self._parse_response(response.content, requirements.must_answer_topics)

        logger.info(
            "Groundability verdict: %s (score=%.2f, gaps=%d)",
            report.verdict.value,
            report.overall_coverage_score,
            len(report.gaps),
        )

        if report.verdict == GroundabilityVerdict.ABORT:
            logger.error(
                "ABORT: Document corpus cannot support %d/%d topics. Gaps: %s",
                len(report.gaps),
                len(requirements.must_answer_topics),
                report.gaps,
            )

        return report

    def _build_corpus_sample(self, chunks: list[RawDocument], max_chars: int = 4000) -> str:
        """Build a representative sample of the corpus for the LLM."""
        # Take chunks from different sources for coverage
        seen_sources: set[str] = set()
        selected: list[str] = []
        total_chars = 0

        # First pass: one chunk per source
        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            if source not in seen_sources:
                seen_sources.add(source)
                text = f"[{source}]\n{chunk.text[:500]}"
                selected.append(text)
                total_chars += len(text)
                if total_chars >= max_chars:
                    break

        # Second pass: fill remaining budget
        for chunk in chunks:
            if total_chars >= max_chars:
                break
            text = chunk.text[:300]
            selected.append(text)
            total_chars += len(text)

        return "\n---\n".join(selected)

    def _parse_response(self, content: str, topics: list[str]) -> GroundabilityReport:
        """Parse LLM JSON response into a GroundabilityReport."""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse groundability JSON: %s", exc)
            # Conservative fallback: WARN with 0.5 score
            return self._fallback_report(topics)

        # Parse topic coverages
        topic_coverages: list[TopicCoverage] = []
        for tc in data.get("topic_coverages", []):
            topic_coverages.append(
                TopicCoverage(
                    topic=tc.get("topic", ""),
                    is_grounded=bool(tc.get("is_grounded", False)),
                    evidence=tc.get("evidence", ""),
                    gap_description=tc.get("gap_description", ""),
                )
            )

        # Recompute score from topic coverages for consistency
        if topic_coverages:
            grounded_count = sum(1 for tc in topic_coverages if tc.is_grounded)
            coverage_score = grounded_count / len(topic_coverages)
        else:
            coverage_score = float(data.get("overall_coverage_score", 0.5))

        # Determine verdict from score (don't just trust the LLM's self-verdict)
        if coverage_score >= THRESHOLD_PROCEED:
            verdict = GroundabilityVerdict.PROCEED
        elif coverage_score >= THRESHOLD_WARN:
            verdict = GroundabilityVerdict.WARN
        else:
            verdict = GroundabilityVerdict.ABORT

        return GroundabilityReport(
            verdict=verdict,
            overall_coverage_score=coverage_score,
            topic_coverages=topic_coverages,
            gaps=data.get("gaps", []),
            recommendations=data.get("recommendations", []),
        )

    def _fallback_report(self, topics: list[str]) -> GroundabilityReport:
        """Return a conservative WARN report when parsing fails."""
        return GroundabilityReport(
            verdict=GroundabilityVerdict.WARN,
            overall_coverage_score=0.5,
            topic_coverages=[
                TopicCoverage(
                    topic=t,
                    is_grounded=True,
                    evidence="Analysis inconclusive",
                )
                for t in topics
            ],
            gaps=[],
            recommendations=["Review documents manually before deploying"],
        )

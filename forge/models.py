"""
forge/models.py
---------------
All Pydantic v2 data models for ForgeAI.
These are the contracts between every stage of the pipeline.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ══════════════════════════════════════════════════════════════════════════════
# Enumerations
# ══════════════════════════════════════════════════════════════════════════════


class GroundabilityVerdict(str, Enum):
    PROCEED = "PROCEED"
    WARN = "WARN"
    ABORT = "ABORT"


class EvalCaseType(str, Enum):
    ANSWERABLE = "ANSWERABLE"
    REFUSED = "REFUSED"
    EDGE = "EDGE"


class FailureCategory(str, Enum):
    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"
    PASS = "pass"


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1 – Requirements
# ══════════════════════════════════════════════════════════════════════════════


class RequirementsDoc(BaseModel):
    """Structured output of the Intake Interviewer (Stage 1)."""

    brief: str = Field(..., description="Original one-paragraph brief from requester")
    scope: str = Field(..., description="What the agent is for")
    audience: str = Field(..., description="Who will use the agent")
    tone: str = Field(..., description="Formal / friendly / technical / …")
    must_answer_topics: list[str] = Field(
        ..., description="Topics the agent must handle"
    )
    must_refuse_topics: list[str] = Field(
        ..., description="Topics the agent must decline"
    )
    document_summary: str = Field(
        ..., description="Summary of what the uploaded documents cover"
    )
    clarifications: list[str] = Field(
        default_factory=list,
        description="Answers collected during the CLI interview",
    )
    created_at: datetime = Field(default_factory=_utc_now)

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> "RequirementsDoc":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2 – Groundability Guard
# ══════════════════════════════════════════════════════════════════════════════


class TopicCoverage(BaseModel):
    topic: str
    is_grounded: bool
    evidence: str = ""
    gap_description: str = ""


class GroundabilityReport(BaseModel):
    """Output of the Groundability Guard (Stage 2)."""

    verdict: GroundabilityVerdict
    overall_coverage_score: float = Field(ge=0.0, le=1.0)
    topic_coverages: list[TopicCoverage] = Field(default_factory=list)
    gaps: list[str] = Field(
        default_factory=list,
        description="Topics in requirements not supported by documents",
    )
    recommendations: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3 – Agent Definition
# ══════════════════════════════════════════════════════════════════════════════


class RetrievalConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    strategy: str = "mmr"  # mmr | similarity | hybrid


class OutputContract(BaseModel):
    """Constraints the generated agent must respect in every response."""

    max_response_tokens: int = 500
    must_cite_sources: bool = True
    refuse_out_of_scope: bool = True
    response_format: str = "markdown"  # markdown | plain | json


class AgentDefinition(BaseModel):
    """Complete declarative definition of a generated agent (Stage 3)."""

    name: str
    description: str
    system_prompt: str
    retrieval_config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    selected_tools: list[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    document_paths: list[str] = Field(default_factory=list)
    version: int = 1
    created_at: datetime = Field(default_factory=_utc_now)

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> "AgentDefinition":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def fingerprint(self) -> str:
        """Hash the system prompt for change tracking."""
        return hashlib.sha256(self.system_prompt.encode()).hexdigest()[:12]


# ══════════════════════════════════════════════════════════════════════════════
# Stage 4 – Eval Set
# ══════════════════════════════════════════════════════════════════════════════


class EvalCase(BaseModel):
    """A single test case in the eval set (Stage 4)."""

    case_id: str
    case_type: EvalCaseType
    question: str
    expected_answer: str = ""
    expected_refusal: bool = False
    source_documents: list[str] = Field(
        default_factory=list,
        description="Which document(s) contain the answer",
    )
    key_facts: list[str] = Field(
        default_factory=list,
        description="Specific facts that must appear in a correct answer",
    )
    is_multi_document: bool = False

    @field_validator("expected_refusal")
    @classmethod
    def validate_refusal(cls, v: bool, info: Any) -> bool:
        return v

    @model_validator(mode="after")
    def check_consistency(self) -> "EvalCase":
        if self.case_type == EvalCaseType.REFUSED and not self.expected_refusal:
            self.expected_refusal = True
        return self


class EvalSet(BaseModel):
    """Full eval set for an agent (Stage 4 output)."""

    agent_name: str
    cases: list[EvalCase] = Field(default_factory=list)
    generation_prompt_hash: str = ""
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("cases")
    @classmethod
    def minimum_cases(cls, v: list[EvalCase]) -> list[EvalCase]:
        # Relaxed here; enforced with assertion at generation time
        return v

    def has_minimum_coverage(self) -> bool:
        """Check 20+ cases with all three types present."""
        types_present = {c.case_type for c in self.cases}
        return (
            len(self.cases) >= 20
            and EvalCaseType.ANSWERABLE in types_present
            and EvalCaseType.REFUSED in types_present
            and EvalCaseType.EDGE in types_present
        )

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path | str) -> "EvalSet":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


# ══════════════════════════════════════════════════════════════════════════════
# Stage 5 – Judge Results
# ══════════════════════════════════════════════════════════════════════════════


class JudgeResult(BaseModel):
    """Scoring for a single eval case (Stage 5)."""

    case_id: str
    case_type: EvalCaseType
    agent_response: str
    is_grounded: bool
    is_correct: bool
    is_refused_correctly: bool
    score: float = Field(ge=0.0, le=1.0)
    failure_category: FailureCategory = FailureCategory.PASS
    llm_reasoning: str = ""
    deterministic_checks: dict[str, bool] = Field(default_factory=dict)


class ScorecardIteration(BaseModel):
    """Aggregate scores for one iteration (Stage 5 / 6)."""

    iteration: int
    total_cases: int
    passed: int
    failed: int
    overall_score: float
    score_by_type: dict[str, float] = Field(default_factory=dict)
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    judge_results: list[JudgeResult] = Field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        if self.total_cases == 0:
            return 0.0
        return self.passed / self.total_cases


# ══════════════════════════════════════════════════════════════════════════════
# Stage 6 – Iteration Logs
# ══════════════════════════════════════════════════════════════════════════════


class IterationLog(BaseModel):
    """Log entry for one critic-optimizer iteration (Stage 6)."""

    iteration: int
    agent_version_before: int
    agent_version_after: int
    dominant_failure_category: FailureCategory
    failures_addressed: list[str]
    change_description: str
    change_rationale: str
    score_before: float
    score_after: float
    score_delta: float = 0.0
    timestamp: datetime = Field(default_factory=_utc_now)

    @model_validator(mode="after")
    def compute_delta(self) -> "IterationLog":
        self.score_delta = self.score_after - self.score_before
        return self


# ══════════════════════════════════════════════════════════════════════════════
# Stage 7 – Final Report
# ══════════════════════════════════════════════════════════════════════════════


class FinalReport(BaseModel):
    """Honest final report (Stage 7)."""

    run_id: str
    agent_definition: AgentDefinition
    requirements: RequirementsDoc
    groundability: GroundabilityReport
    eval_set_summary: dict[str, Any] = Field(default_factory=dict)
    scorecards: list[ScorecardIteration] = Field(default_factory=list)
    iteration_logs: list[IterationLog] = Field(default_factory=list)
    final_score: float = 0.0
    still_failing: list[str] = Field(default_factory=list)
    still_passing: list[str] = Field(default_factory=list)
    honest_assessment: str = ""
    total_tokens_used: int = 0
    total_iterations: int = 0
    created_at: datetime = Field(default_factory=_utc_now)

    def to_json(self, path: Path | str) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    def to_markdown(self, path: Path) -> None:
        """Write a human-readable Markdown report."""
        lines = [
            f"# ForgeAI Final Report — {self.agent_definition.name}",
            f"\n**Run ID**: `{self.run_id}`  ",
            f"**Generated**: {self.created_at.strftime('%Y-%m-%d %H:%M UTC')}  ",
            f"**Final Score**: {self.final_score:.1%}  ",
            f"**Total Iterations**: {self.total_iterations}  ",
            f"**Total Tokens Used**: {self.total_tokens_used:,}",
            "\n---\n",
            "## Agent Description",
            f"\n{self.agent_definition.description}",
            "\n---\n",
            "## Groundability",
            f"\n- **Verdict**: {self.groundability.verdict.value}",
            f"- **Coverage Score**: {self.groundability.overall_coverage_score:.1%}",
        ]
        if self.groundability.gaps:
            lines.append(f"- **Gaps**: {', '.join(self.groundability.gaps)}")

        lines += ["\n---\n", "## Scorecard per Iteration\n"]
        for sc in self.scorecards:
            lines.append(
                f"| Iteration {sc.iteration} | Score: {sc.overall_score:.1%} "
                f"| Passed: {sc.passed}/{sc.total_cases} |"
            )

        lines += ["\n---\n", "## Iteration Changes\n"]
        for log in self.iteration_logs:
            lines += [
                f"### Iteration {log.iteration}",
                f"- **Category fixed**: {log.dominant_failure_category.value}",
                f"- **Change**: {log.change_description}",
                f"- **Rationale**: {log.change_rationale}",
                f"- **Score**: {log.score_before:.1%} → {log.score_after:.1%} "
                f"(Δ {log.score_delta:+.1%})",
                "",
            ]

        lines += ["\n---\n", "## What Still Fails\n"]
        for f in self.still_failing:
            lines.append(f"- {f}")

        lines += ["\n---\n", "## What Passes\n"]
        for p in self.still_passing[:10]:  # top 10
            lines.append(f"- {p}")

        lines += ["\n---\n", "## Honest Assessment\n", self.honest_assessment]

        path.write_text("\n".join(lines), encoding="utf-8")

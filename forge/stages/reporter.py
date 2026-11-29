"""
forge/stages/reporter.py
--------------------------
Stage 7: Honest Reporter
Produces the final human-readable + machine-readable report.
Explicitly states what still fails and why. 
A factory that claims 100% is suspicious; one that explains its 78% gets hired.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from forge.llm_client import LLMClient
from forge.models import (
    AgentDefinition,
    EvalSet,
    FinalReport,
    GroundabilityReport,
    IterationLog,
    RequirementsDoc,
    ScorecardIteration,
    FailureCategory,
)

logger = logging.getLogger(__name__)
console = Console()

REPORTER_SYSTEM = """\
You are writing an honest, professional quality report for an AI agent factory.
Your report must be brutally honest. Do not oversell. Do not hide failures.
A factory that explains its 78% score is better than one that claims 100%.

Write 2-3 paragraphs covering:
1. What the agent does well (with specific evidence)
2. What still fails and the likely root cause
3. What a human reviewer should check before deploying

Output plain text, no JSON, no markdown headers.
"""


class Reporter:
    """
    Stage 7: Produces the honest final report.
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def produce(
        self,
        agent_def: AgentDefinition,
        requirements: RequirementsDoc,
        groundability: GroundabilityReport,
        eval_set: EvalSet,
        scorecards: list[ScorecardIteration],
        iteration_logs: list[IterationLog],
        output_dir: Path,
    ) -> FinalReport:
        """
        Generate the final report and write it to disk.
        
        Args:
            agent_def: Final (best) agent definition.
            requirements: Stage 1 output.
            groundability: Stage 2 output.
            eval_set: Stage 4 output.
            scorecards: All iteration scorecards (Stage 5/6).
            iteration_logs: Critic-optimizer logs (Stage 6).
            output_dir: Directory to write report files.
        
        Returns:
            FinalReport (also written to output_dir).
        """
        console.print(Panel("[bold green]Stage 7: Generating Final Report[/bold green]"))
        logger.info("Producing final report for '%s'", agent_def.name)

        # Select the scorecard corresponding to the final (best) agent,
        # falling back to the best complete scorecard if needed.
        complete_scorecards = [
            sc for sc in scorecards
            if sc.total_cases >= len(eval_set.cases)
        ]
        pool = complete_scorecards or scorecards
        final_scorecard = (
            max(pool, key=lambda sc: sc.overall_score) if pool else None
        )
        final_score = final_scorecard.overall_score if final_scorecard else 0.0

        # Collect still-failing and still-passing cases
        still_failing: list[str] = []
        still_passing: list[str] = []
        if final_scorecard:
            for result in final_scorecard.judge_results:
                case_summary = (
                    f"[{result.case_id}] {result.case_type.value}: "
                    f"score={result.score:.2f} | {result.failure_category.value}"
                )
                if result.failure_category != FailureCategory.PASS:
                    still_failing.append(case_summary)
                else:
                    still_passing.append(case_summary)

        # Generate honest assessment text via LLM
        honest_assessment = self._generate_assessment(
            agent_def=agent_def,
            final_score=final_score,
            still_failing=still_failing,
            scorecards=scorecards,
            iteration_logs=iteration_logs,
        )

        # Build the eval set summary
        eval_summary = {
            "total_cases": len(eval_set.cases),
            "answerable": sum(1 for c in eval_set.cases if c.case_type.value == "ANSWERABLE"),
            "refused": sum(1 for c in eval_set.cases if c.case_type.value == "REFUSED"),
            "edge": sum(1 for c in eval_set.cases if c.case_type.value == "EDGE"),
            "generation_prompt_hash": eval_set.generation_prompt_hash,
        }

        run_id = f"{agent_def.name}-{uuid.uuid4().hex[:8]}"

        report = FinalReport(
            run_id=run_id,
            agent_definition=agent_def,
            requirements=requirements,
            groundability=groundability,
            eval_set_summary=eval_summary,
            scorecards=scorecards,
            iteration_logs=iteration_logs,
            final_score=final_score,
            still_failing=still_failing,
            still_passing=still_passing,
            honest_assessment=honest_assessment,
            total_tokens_used=self._llm.tracker.total_tokens,
            total_iterations=len(iteration_logs),
        )

        # Write outputs
        output_dir.mkdir(parents=True, exist_ok=True)
        report.to_json(output_dir / "final_report.json")
        report.to_markdown(output_dir / "final_report.md")
        agent_def.to_json(output_dir / "agent_definition.json")

        self._print_summary(report)
        logger.info("Report written to %s", output_dir)

        return report

    def _generate_assessment(
        self,
        agent_def: AgentDefinition,
        final_score: float,
        still_failing: list[str],
        scorecards: list[ScorecardIteration],
        iteration_logs: list[IterationLog],
    ) -> str:
        """Generate the honest assessment narrative."""
        score_history = [f"Iteration {s.iteration}: {s.overall_score:.1%}" for s in scorecards]
        failures_summary = "\n".join(still_failing[:8]) if still_failing else "None"

        prompt = f"""\
Agent: {agent_def.name}
Description: {agent_def.description}
Final Score: {final_score:.1%}
Score History: {" → ".join(score_history)}

Changes made:
{chr(10).join(f"- Iteration {l.iteration}: {l.change_description} ({l.score_before:.1%}→{l.score_after:.1%})" for l in iteration_logs) or "No changes (single pass)"}

Still failing cases:
{failures_summary}

Write an honest 2-3 paragraph assessment of this agent's quality, what works, what fails, and deployment readiness.
Be specific. Don't be diplomatic about real failures.
"""
        tracker = getattr(self._llm, "tracker", None)
        if tracker is not None and tracker.is_budget_exhausted() is True:
            return self._deterministic_assessment(
                agent_def, final_score, still_failing, scorecards, iteration_logs
            )

        response = self._llm.complete(
            prompt=prompt,
            system=REPORTER_SYSTEM,
            stage="reporter",
            max_tokens=600,
            temperature=0.3,
        )
        if response.content == "[BUDGET_EXHAUSTED]":
            return self._deterministic_assessment(
                agent_def, final_score, still_failing, scorecards, iteration_logs
            )
        return response.content

    def _deterministic_assessment(
        self,
        agent_def: AgentDefinition,
        final_score: float,
        still_failing: list[str],
        scorecards: list[ScorecardIteration],
        iteration_logs: list[IterationLog],
    ) -> str:
        """Fallback assessment when token budget prevented calling the reporter LLM."""
        score_history = " -> ".join(
            f"Iter {s.iteration}: {s.overall_score:.1%}" for s in scorecards
        )
        failures_preview = "; ".join(still_failing[:5]) if still_failing else "None"
        return (
            f"Agent '{agent_def.name}' achieved a best evaluated score of {final_score:.1%} "
            f"across {len(iteration_logs)} optimization iteration(s) ({score_history}). "
            f"Token budget was reached before generating a narrative review.\n\n"
            f"Remaining failing cases ({len(still_failing)}): {failures_preview}. "
            f"A human reviewer should inspect the still-failing cases above and consider "
            f"increasing FORGE_TOKEN_BUDGET or adjusting retrieval/prompt rules before deployment."
        )

    def _print_summary(self, report: FinalReport) -> None:
        """Print a final summary to the console."""
        color = "green" if report.final_score >= 0.75 else "yellow" if report.final_score >= 0.5 else "red"
        console.print(
            Panel(
                f"[bold]Agent:[/bold] {report.agent_definition.name}\n"
                f"[bold]Final Score:[/bold] [{color}]{report.final_score:.1%}[/{color}]\n"
                f"[bold]Iterations:[/bold] {report.total_iterations}\n"
                f"[bold]Tokens Used:[/bold] {report.total_tokens_used:,}\n"
                f"[bold]Still Failing:[/bold] {len(report.still_failing)} cases\n"
                f"[bold]Still Passing:[/bold] {len(report.still_passing)} cases",
                title="[bold green]ForgeAI Run Complete[/bold green]",
                border_style="green",
            )
        )

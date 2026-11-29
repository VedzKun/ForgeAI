"""
forge/stages/optimizer.py
--------------------------
Stage 6: Critic-Optimizer Loop
Runs evals → classifies failures → applies targeted fix → re-runs.
Maximum 3 iterations. Every change is logged.
"""
from __future__ import annotations

import logging
from collections import Counter

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from forge.llm_client import LLMClient
from forge.models import (
    AgentDefinition,
    EvalSet,
    FailureCategory,
    IterationLog,
    ScorecardIteration,
)
from forge.stages.generator import AgentGenerator
from forge.stages.judge import Judge

logger = logging.getLogger(__name__)
console = Console()

PASS_THRESHOLD = 0.80  # Stop early if score hits 80%


class CriticOptimizerLoop:
    """
    Stage 6: Iteratively improves the agent by diagnosing failures and applying fixes.
    
    Strategy:
    1. Run eval set against current agent
    2. Identify dominant failure category
    3. Apply targeted fix (not full regeneration)
    4. Re-run; log before/after scores
    5. Stop at 3 iterations OR if score ≥ 80%
    """

    def __init__(
        self,
        llm_client: LLMClient,
        generator: AgentGenerator,
        judge: Judge,
        max_iterations: int = 3,
    ) -> None:
        self._llm = llm_client
        self._generator = generator
        self._judge = judge
        self._max_iterations = max_iterations

    def run(
        self,
        agent_def: AgentDefinition,
        eval_set: EvalSet,
        agent_runner_factory: Any,
        initial_scorecard: ScorecardIteration | None = None,
    ) -> tuple[AgentDefinition, list[ScorecardIteration], list[IterationLog]]:
        """
        Run the full critic-optimizer loop without redundant re-scoring.

        Args:
            agent_def: Initial agent definition.
            eval_set: Eval set to judge against.
            agent_runner_factory: Callable(AgentDefinition) -> runner_callable.
            initial_scorecard: Optional Stage 5 scorecard to avoid duplicate iter-0 eval.

        Returns:
            (best_agent_def, new_scorecards, iteration_logs)
        """
        console.print("\n[bold magenta]Stage 6: Critic-Optimizer Loop[/bold magenta]")
        logger.info("Starting optimizer loop (max_iterations=%d)", self._max_iterations)

        scorecards: list[ScorecardIteration] = []
        iteration_logs: list[IterationLog] = []

        # Obtain iteration-0 scorecard once (reuse Stage 5 if provided)
        if initial_scorecard is not None:
            current_scorecard = initial_scorecard
        else:
            runner = agent_runner_factory(agent_def)
            current_scorecard = self._judge.score_all(
                eval_set=eval_set,
                agent_def=agent_def,
                agent_runner=runner,
                iteration=0,
            )
            scorecards.append(current_scorecard)

        self._print_scorecard(current_scorecard)

        current_agent = agent_def
        best_agent = agent_def
        best_scorecard = current_scorecard

        for iteration in range(self._max_iterations):
            score = current_scorecard.overall_score

            # Early stop: good enough
            if score >= PASS_THRESHOLD:
                console.print(
                    f"[green]✓ Score {score:.1%} ≥ {PASS_THRESHOLD:.0%} threshold. Stopping early.[/green]"
                )
                logger.info("Early stop at iteration %d: score=%.3f", iteration, score)
                break

            # Budget check before starting a new fix+eval cycle
            if self._llm.tracker.is_budget_exhausted():
                console.print("[yellow]⚠ Token budget exhausted. Stopping optimizer.[/yellow]")
                break

            # Classify failures and select fix
            dominant_category, failing_details = self._classify_failures(
                current_scorecard, eval_set
            )
            if dominant_category == FailureCategory.PASS or not failing_details:
                console.print("[green]✓ No failures remaining. Stopping.[/green]")
                break

            console.print(f"\n[bold]── Optimization Iteration {iteration + 1}/{self._max_iterations} ──[/bold]")
            console.print(
                f"[yellow]Dominant failure: {dominant_category.value}[/yellow] "
                f"({len(failing_details)} cases)"
            )

            # Apply targeted fix
            updated_agent, change_desc, change_rationale = (
                self._generator.apply_targeted_fix(
                    agent_def=current_agent,
                    failure_category=dominant_category.value,
                    failing_cases=failing_details,
                    iteration=iteration + 1,
                )
            )

            if self._llm.tracker.is_budget_exhausted():
                console.print("[yellow]⚠ Token budget exhausted during fix. Stopping.[/yellow]")
                break

            # Re-score fixed agent once
            runner_updated = agent_runner_factory(updated_agent)
            updated_scorecard = self._judge.score_all(
                eval_set=eval_set,
                agent_def=updated_agent,
                agent_runner=runner_updated,
                iteration=iteration + 1,
            )

            # Guard against partial scorecard caused by mid-eval budget exhaustion
            if len(updated_scorecard.judge_results) < len(eval_set.cases):
                console.print(
                    f"[yellow]⚠ Token budget exhausted after "
                    f"{len(updated_scorecard.judge_results)}/{len(eval_set.cases)} cases. "
                    f"Keeping best evaluated agent ({best_scorecard.overall_score:.1%}).[/yellow]"
                )
                break

            updated_score = updated_scorecard.overall_score

            # Log the change
            log_entry = IterationLog(
                iteration=iteration + 1,
                agent_version_before=current_agent.version,
                agent_version_after=updated_agent.version,
                dominant_failure_category=dominant_category,
                failures_addressed=[d.split(":", 1)[0] for d in failing_details[:10]],
                change_description=change_desc,
                change_rationale=change_rationale,
                score_before=score,
                score_after=updated_score,
            )
            iteration_logs.append(log_entry)
            scorecards.append(updated_scorecard)
            self._print_scorecard(updated_scorecard)

            console.print(
                f"[cyan]Fix applied:[/cyan] {change_desc}\n"
                f"[cyan]Score:[/cyan] {score:.1%} → {updated_score:.1%} "
                f"([{'green' if log_entry.score_delta > 0 else 'red'}]"
                f"{log_entry.score_delta:+.1%}[/])"
            )

            # Keep best-performing agent so a regression doesn't cascade
            if updated_score >= best_scorecard.overall_score:
                best_agent = updated_agent
                best_scorecard = updated_scorecard
            else:
                console.print(
                    f"[dim]Score did not improve; retaining best agent "
                    f"(v{best_agent.version}, {best_scorecard.overall_score:.1%}).[/dim]"
                )

            current_agent = best_agent
            current_scorecard = best_scorecard

        return best_agent, scorecards, iteration_logs

    def _classify_failures(
        self,
        scorecard: ScorecardIteration,
        eval_set: EvalSet | None = None,
    ) -> tuple[FailureCategory, list[str]]:
        """
        Find the dominant failure category and return rich failure descriptions
        (including the question text and judge reasoning when available).
        """
        failures = [
            r for r in scorecard.judge_results
            if r.failure_category != FailureCategory.PASS
        ]

        if not failures:
            return FailureCategory.PASS, []

        # Count by category
        category_counts = Counter(r.failure_category for r in failures)
        dominant = category_counts.most_common(1)[0][0]

        questions_by_id = (
            {c.case_id: c.question for c in eval_set.cases} if eval_set else {}
        )

        failing_details: list[str] = []
        for r in failures:
            if r.failure_category != dominant:
                continue
            q = questions_by_id.get(r.case_id, "")
            reason = r.llm_reasoning[:140] if r.llm_reasoning else ""
            if q and reason:
                failing_details.append(f"{r.case_id} (Q: {q[:90]}): {reason}")
            elif reason:
                failing_details.append(f"{r.case_id}: {reason}")
            else:
                failing_details.append(r.case_id)

        return dominant, failing_details

    def _print_scorecard(self, scorecard: ScorecardIteration) -> None:
        """Rich pretty-print the scorecard."""
        table = Table(title=f"Iteration {scorecard.iteration} Scorecard")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")

        table.add_row("Overall Score", f"{scorecard.overall_score:.1%}")
        table.add_row("Passed", f"{scorecard.passed}/{scorecard.total_cases}")
        table.add_row("Pass Rate", f"{scorecard.pass_rate:.1%}")

        for case_type, type_score in scorecard.score_by_type.items():
            table.add_row(f"Score ({case_type})", f"{type_score:.1%}")

        for category, count in scorecard.failure_breakdown.items():
            if category != "pass":
                table.add_row(f"Failures: {category}", str(count))

        console.print(table)

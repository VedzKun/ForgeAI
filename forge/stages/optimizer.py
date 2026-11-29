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
        agent_runner_factory: any,
    ) -> tuple[AgentDefinition, list[ScorecardIteration], list[IterationLog]]:
        """
        Run the full critic-optimizer loop.
        
        Args:
            agent_def: Initial agent definition.
            eval_set: Eval set to judge against.
            agent_runner_factory: Callable(AgentDefinition) -> runner_callable
        
        Returns:
            (best_agent_def, scorecards, iteration_logs)
        """
        console.print("\n[bold magenta]Stage 6: Critic-Optimizer Loop[/bold magenta]")
        logger.info("Starting optimizer loop (max_iterations=%d)", self._max_iterations)

        scorecards: list[ScorecardIteration] = []
        iteration_logs: list[IterationLog] = []
        current_agent = agent_def

        for iteration in range(self._max_iterations):
            console.print(f"\n[bold]── Iteration {iteration + 1}/{self._max_iterations} ──[/bold]")

            # Score current agent
            runner = agent_runner_factory(current_agent)
            scorecard = self._judge.score_all(
                eval_set=eval_set,
                agent_def=current_agent,
                agent_runner=runner,
                iteration=iteration,
            )
            scorecards.append(scorecard)

            self._print_scorecard(scorecard)
            score = scorecard.overall_score

            # Early stop: good enough
            if score >= PASS_THRESHOLD:
                console.print(
                    f"[green]✓ Score {score:.1%} ≥ {PASS_THRESHOLD:.0%} threshold. Stopping early.[/green]"
                )
                logger.info("Early stop at iteration %d: score=%.3f", iteration + 1, score)
                break

            # Budget check
            if self._llm.tracker.is_budget_exhausted():
                console.print("[yellow]⚠ Token budget exhausted. Stopping.[/yellow]")
                break

            # Last iteration: no point applying a fix we won't re-evaluate
            if iteration == self._max_iterations - 1:
                console.print("[dim]Final iteration — no further fix applied.[/dim]")
                break

            # Classify failures and select fix
            dominant_category, failing_case_ids = self._classify_failures(scorecard)
            console.print(
                f"[yellow]Dominant failure: {dominant_category.value}[/yellow] "
                f"({len(failing_case_ids)} cases)"
            )

            # Apply targeted fix
            updated_agent, change_desc, change_rationale = (
                self._generator.apply_targeted_fix(
                    agent_def=current_agent,
                    failure_category=dominant_category.value,
                    failing_cases=failing_case_ids,
                    iteration=iteration + 1,
                )
            )

            # Re-score with fixed agent to get "score_after" for the log
            runner_updated = agent_runner_factory(updated_agent)
            updated_scorecard = self._judge.score_all(
                eval_set=eval_set,
                agent_def=updated_agent,
                agent_runner=runner_updated,
                iteration=iteration + 1,
            )
            updated_score = updated_scorecard.overall_score

            # Log the change
            log_entry = IterationLog(
                iteration=iteration + 1,
                agent_version_before=current_agent.version,
                agent_version_after=updated_agent.version,
                dominant_failure_category=dominant_category,
                failures_addressed=failing_case_ids[:10],
                change_description=change_desc,
                change_rationale=change_rationale,
                score_before=score,
                score_after=updated_score,
            )
            iteration_logs.append(log_entry)

            console.print(
                f"[cyan]Fix applied:[/cyan] {change_desc}\n"
                f"[cyan]Score:[/cyan] {score:.1%} → {updated_score:.1%} "
                f"([{'green' if log_entry.score_delta > 0 else 'red'}]"
                f"{log_entry.score_delta:+.1%}[/])"
            )

            # Update: use the updated scorecard as well
            scorecards.append(updated_scorecard)
            current_agent = updated_agent

        return current_agent, scorecards, iteration_logs

    def _classify_failures(
        self,
        scorecard: ScorecardIteration,
    ) -> tuple[FailureCategory, list[str]]:
        """
        Find the dominant failure category and return failing case IDs.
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

        # Get case IDs for the dominant category
        failing_ids = [
            r.case_id
            for r in failures
            if r.failure_category == dominant
        ]

        return dominant, failing_ids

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

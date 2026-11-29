"""
forge/pipeline.py
------------------
Main ForgeAI pipeline orchestrator.
Ties together all 8 stages into a single run() call.
"""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from rich.console import Console

from forge.config import settings
from forge.llm_client import LLMClient, UsageTracker
from forge.models import AgentDefinition, FinalReport, GroundabilityVerdict
from forge.retrieval.chunker import chunk_documents
from forge.retrieval.document_loader import load_documents
from forge.retrieval.retriever import HybridRetriever
from forge.retrieval.vector_store import VectorStore
from forge.runner.agent_runner import AgentRunner, build_runner_factory
from forge.stages.eval_generator import EvalGenerator
from forge.stages.generator import AgentGenerator
from forge.stages.groundability import GroundabilityGuard
from forge.stages.intake import IntakeInterviewer
from forge.stages.judge import Judge
from forge.stages.optimizer import CriticOptimizerLoop
from forge.stages.reporter import Reporter
from forge.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
console = Console()


def run_pipeline(
    brief: str,
    doc_folder: Path,
    output_dir: Path | None = None,
    interactive: bool = True,
    provided_answers: list[str] | None = None,
    csv_path: str = "",
    max_iterations: int | None = None,
) -> FinalReport:
    """
    Execute the full ForgeAI pipeline end-to-end.
    
    Args:
        brief: One-paragraph description of what agent to build.
        doc_folder: Path to the folder containing source documents.
        output_dir: Where to save artifacts (defaults to artifacts/<run_id>/).
        interactive: Whether to prompt for clarifying questions in CLI.
        provided_answers: Pre-supplied answers for non-interactive mode.
        csv_path: Optional path to a CSV file for the csv_lookup tool.
        max_iterations: Override the max optimizer iterations (default from config).
    
    Returns:
        FinalReport with all results, artifacts, and honest assessment.
    """
    run_id = uuid.uuid4().hex[:12]
    settings.refresh_from_env()
    logger.info("ForgeAI pipeline started (run_id=%s)", run_id)
    console.rule(f"[bold blue]ForgeAI Pipeline — Run {run_id}[/bold blue]")

    # Setup
    tracker = UsageTracker()
    llm = LLMClient(usage_tracker=tracker)
    tool_registry = ToolRegistry(csv_path=csv_path)
    max_iter = max_iterations or settings.forge_max_iterations

    output_dir = output_dir or (settings.artifacts_dir / run_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: Intake ────────────────────────────────────────────────────────
    console.rule("[cyan]Stage 1: Intake[/cyan]")
    interviewer = IntakeInterviewer(llm, interactive=interactive)
    requirements = interviewer.run(
        brief=brief,
        doc_folder=doc_folder,
        provided_answers=provided_answers,
    )
    requirements.to_json(output_dir / "requirements.json")

    # ── Load & chunk documents ─────────────────────────────────────────────────
    console.print("[dim]Loading and indexing documents...[/dim]")
    all_docs = load_documents(doc_folder)
    chunks = chunk_documents(
        all_docs,
        chunk_size=settings.forge_chunk_size,
        chunk_overlap=settings.forge_chunk_overlap,
    )
    vector_store = VectorStore(run_id=run_id)
    vector_store.index(chunks)
    retriever = HybridRetriever(vector_store, chunks)

    # ── Stage 2: Groundability Guard ───────────────────────────────────────────
    console.rule("[cyan]Stage 2: Groundability Guard[/cyan]")
    guard = GroundabilityGuard(llm)
    groundability = guard.check(requirements, chunks)
    groundability.to_json(output_dir / "groundability_report.json")

    if groundability.verdict == GroundabilityVerdict.ABORT:
        console.print(
            f"[bold red]ABORT: Document corpus cannot support the requirements.[/bold red]\n"
            f"Gaps: {', '.join(groundability.gaps)}\n"
            f"Coverage: {groundability.overall_coverage_score:.1%}\n"
            f"This prevents generating an agent that would hallucinate."
        )
        # Return partial report
        raise ValueError(
            f"Groundability check FAILED (coverage={groundability.overall_coverage_score:.1%}). "
            f"Gaps: {groundability.gaps}. "
            f"Please provide documents that cover: {', '.join(groundability.gaps)}"
        )

    if groundability.verdict == GroundabilityVerdict.WARN:
        console.print(
            f"[yellow]WARNING: Some topics not fully grounded "
            f"(coverage={groundability.overall_coverage_score:.1%}). "
            f"Proceeding with caution.[/yellow]"
        )

    # ── Stage 3: Agent Generator ───────────────────────────────────────────────
    console.rule("[cyan]Stage 3: Agent Generator[/cyan]")
    generator = AgentGenerator(llm, tool_registry)

    # Build round-robin doc sample covering all uploaded source files
    by_source: dict[str, list] = {}
    for c in chunks:
        by_source.setdefault(c.metadata.get("source", "?"), []).append(c)
    sample_chunks = []
    idx = 0
    while len(sample_chunks) < 8:
        added = False
        for src_chunks in by_source.values():
            if idx < len(src_chunks):
                sample_chunks.append(src_chunks[idx])
                added = True
                if len(sample_chunks) >= 8:
                    break
        if not added:
            break
        idx += 1
    doc_sample = "\n---\n".join(
        f"[{c.metadata.get('source', '?')}]\n{c.text[:400]}" for c in sample_chunks
    )
    document_paths = list({c.metadata.get("source_path", "") for c in chunks if c.metadata.get("source_path")})

    agent_def = generator.generate(
        requirements=requirements,
        doc_sample=doc_sample,
        document_paths=document_paths,
    )
    agent_def.to_json(output_dir / "agent_definition_v1.json")

    # Configure csv tool if applicable
    if csv_path and "csv_lookup" in agent_def.selected_tools:
        tool_registry.set_csv_path(csv_path)

    # ── Stage 4: Eval Generator ────────────────────────────────────────────────
    console.rule("[cyan]Stage 4: Eval Generator[/cyan]")
    eval_gen = EvalGenerator(llm)
    eval_set = eval_gen.generate(
        agent_def=agent_def,
        requirements=requirements,
        chunks=chunks,
    )
    eval_set.to_json(output_dir / "eval_set.json")

    # ── Build runner factory ───────────────────────────────────────────────────
    # Pre-index once; iterations only change the system prompt
    def runner_factory(ad: AgentDefinition):
        runner = AgentRunner(ad, run_id, llm)
        runner._retriever = retriever
        return runner

    # ── Stage 5: Initial Judge ─────────────────────────────────────────────────
    console.rule("[cyan]Stage 5: Initial Evaluation[/cyan]")
    judge = Judge(llm, retriever)

    initial_runner = runner_factory(agent_def)
    initial_scorecard = judge.score_all(
        eval_set=eval_set,
        agent_def=agent_def,
        agent_runner=initial_runner,
        iteration=0,
    )

    # ── Stage 6: Critic-Optimizer Loop ─────────────────────────────────────────
    console.rule("[cyan]Stage 6: Critic-Optimizer Loop[/cyan]")
    optimizer = CriticOptimizerLoop(
        llm_client=llm,
        generator=generator,
        judge=judge,
        max_iterations=max_iter,
    )

    best_agent, opt_scorecards, iteration_logs = optimizer.run(
        agent_def=agent_def,
        eval_set=eval_set,
        agent_runner_factory=runner_factory,
        initial_scorecard=initial_scorecard,
    )

    # Combine initial scorecard with optimizer iteration scorecards
    all_scorecards = [initial_scorecard, *opt_scorecards]

    # Save final agent definition
    best_agent.to_json(output_dir / "agent_definition_final.json")

    # Save iteration logs
    import json
    logs_data = [log.model_dump(mode="json") for log in iteration_logs]
    (output_dir / "iteration_logs.json").write_text(
        json.dumps(logs_data, indent=2, default=str), encoding="utf-8"
    )

    # ── Stage 7: Reporter ──────────────────────────────────────────────────────
    console.rule("[cyan]Stage 7: Final Report[/cyan]")
    reporter = Reporter(llm)
    final_report = reporter.produce(
        agent_def=best_agent,
        requirements=requirements,
        groundability=groundability,
        eval_set=eval_set,
        scorecards=all_scorecards,
        iteration_logs=iteration_logs,
        output_dir=output_dir,
    )

    console.print(f"\n[bold green]✓ All artifacts saved to:[/bold green] {output_dir}")
    return final_report

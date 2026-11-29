"""
cli/main.py
-----------
ForgeAI Command-Line Interface (Typer).
Provides three commands:
  forge  - Run the full pipeline on a brief + document folder
  chat   - Run a generated agent definition in an interactive chat session
  demo   - Run one of the two built-in demo scenarios
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.prompt import Prompt

app = typer.Typer(
    name="forgeai",
    help="ForgeAI: The machine that builds AI agents.",
    add_completion=False,
)
console = Console()


def _setup_logging(log_level: str = "INFO") -> None:
    logging.basicConfig(
        level=log_level.upper(),
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


@app.command("forge")
def forge_cmd(
    brief: str = typer.Argument(..., help="One-paragraph description of the agent to build"),
    docs: Path = typer.Argument(..., help="Path to the folder containing source documents"),
    output: Path = typer.Option(None, "--output", "-o", help="Output directory for artifacts"),
    csv: str = typer.Option("", "--csv", help="Path to CSV file for the csv_lookup tool"),
    iterations: int = typer.Option(3, "--iterations", "-n", help="Max optimizer iterations (1-5)"),
    non_interactive: bool = typer.Option(False, "--non-interactive", "-y", help="Skip clarifying questions"),
    log_level: str = typer.Option("INFO", "--log-level", help="Log level (DEBUG/INFO/WARNING)"),
) -> None:
    """
    Run the full ForgeAI pipeline on a brief + document folder.
    
    Produces: requirements, agent definition, eval set, scorecards, final report.
    """
    _setup_logging(log_level)

    console.print(
        Panel(
            "[bold blue]ForgeAI[/bold blue] — The machine that builds AI agents\n"
            f"Brief: {brief[:80]}{'...' if len(brief) > 80 else ''}\n"
            f"Documents: {docs}",
            title="Starting ForgeAI Pipeline",
            border_style="blue",
        )
    )

    if not docs.exists():
        console.print(f"[red]Error: Document folder not found: {docs}[/red]")
        raise typer.Exit(1)

    try:
        from forge.pipeline import run_pipeline
        from dotenv import load_dotenv
        load_dotenv()

        report = run_pipeline(
            brief=brief,
            doc_folder=docs,
            output_dir=output,
            interactive=not non_interactive,
            csv_path=csv,
            max_iterations=iterations,
        )

        console.print(f"\n[bold green]✓ Pipeline complete![/bold green]")
        console.print(f"Final Score: [bold]{report.final_score:.1%}[/bold]")
        console.print(f"Agent: [bold]{report.agent_definition.name}[/bold]")

    except ValueError as exc:
        console.print(f"\n[red]Pipeline aborted: {exc}[/red]")
        raise typer.Exit(1)
    except Exception as exc:
        console.print(f"\n[red]Pipeline failed: {exc}[/red]")
        logging.exception("Pipeline error")
        raise typer.Exit(1)


@app.command("chat")
def chat_cmd(
    definition: Path = typer.Argument(..., help="Path to agent_definition.json"),
    log_level: str = typer.Option("WARNING", "--log-level", help="Log level"),
) -> None:
    """
    Load a generated agent definition and start an interactive chat session.
    This is the Stage 8 runnable product.
    """
    _setup_logging(log_level)
    from dotenv import load_dotenv
    load_dotenv()

    if not definition.exists():
        console.print(f"[red]Error: Definition file not found: {definition}[/red]")
        raise typer.Exit(1)

    try:
        from forge.runner.agent_runner import AgentRunner

        runner = AgentRunner.from_definition_file(definition)
        runner.initialize()

        console.print(
            Panel(
                f"[bold]Agent:[/bold] {runner._def.name}\n"
                f"[bold]Description:[/bold] {runner._def.description}\n\n"
                f"Type your question below. Type 'quit' or 'exit' to stop.",
                title="[bold green]ForgeAI Chat Runner[/bold green]",
                border_style="green",
            )
        )

        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            except (KeyboardInterrupt, EOFError):
                break

            if user_input.lower().strip() in ("quit", "exit", "q"):
                console.print("[dim]Goodbye![/dim]")
                break

            if not user_input.strip():
                continue

            console.print("[dim]Thinking...[/dim]")
            response = runner.chat(user_input)
            console.print(f"\n[bold green]Agent:[/bold green] {response}")

    except Exception as exc:
        console.print(f"[red]Chat runner failed: {exc}[/red]")
        logging.exception("Chat error")
        raise typer.Exit(1)


@app.command("demo")
def demo_cmd(
    scenario: str = typer.Argument(
        ...,
        help="Demo scenario: 'hr' (HR policy) or 'spares' (ship spares)",
    ),
    iterations: int = typer.Option(2, "--iterations", "-n"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """
    Run one of the two built-in demo scenarios end-to-end.
    """
    _setup_logging(log_level)
    from dotenv import load_dotenv
    load_dotenv()

    demos = {
        "hr": {
            "brief": (
                "I need an assistant that answers HR policy questions for shore staff. "
                "It should cover leave policies, expense reimbursement, code of conduct, "
                "and disciplinary procedures. It must refuse to give legal or medical advice."
            ),
            "docs": Path("demos/run1_hr_policy/documents"),
            "output": Path("demos/run1_hr_policy"),
        },
        "spares": {
            "brief": (
                "I need a ship-spares procurement assistant that helps engineers find "
                "spare parts, check prices, calculate order costs, and understand "
                "supplier lead times. It must refuse to book purchases directly."
            ),
            "docs": Path("demos/run2_ship_spares/documents"),
            "output": Path("demos/run2_ship_spares"),
            "csv": "demos/run2_ship_spares/documents/spares_catalogue.csv",
        },
    }

    if scenario not in demos:
        console.print(f"[red]Unknown demo: {scenario}. Choose 'hr' or 'spares'[/red]")
        raise typer.Exit(1)

    cfg = demos[scenario]
    console.print(f"[bold blue]Running demo: {scenario}[/bold blue]")

    try:
        from forge.pipeline import run_pipeline

        report = run_pipeline(
            brief=cfg["brief"],
            doc_folder=cfg["docs"],
            output_dir=cfg["output"],
            interactive=False,
            csv_path=cfg.get("csv", ""),
            max_iterations=iterations,
        )

        console.print(f"\n[green]Demo '{scenario}' complete! Score: {report.final_score:.1%}[/green]")

    except Exception as exc:
        console.print(f"[red]Demo failed: {exc}[/red]")
        logging.exception("Demo error")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

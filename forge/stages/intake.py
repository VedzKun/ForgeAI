"""
forge/stages/intake.py
-----------------------
Stage 1: Intake Interviewer
Reads the brief, inspects documents, asks ≤5 clarifying questions,
and writes a structured RequirementsDoc.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from forge.llm_client import LLMClient
from forge.models import RequirementsDoc
from forge.retrieval.document_loader import load_documents

logger = logging.getLogger(__name__)
console = Console()

INTAKE_SYSTEM_PROMPT = """\
You are an expert AI requirements analyst for ForgeAI.
Your job is to analyse a user brief and document folder, then produce a \
structured JSON requirements document.

You must output ONLY valid JSON with no markdown code fences.
The JSON must match this schema exactly:
{
  "scope": "string",
  "audience": "string",
  "tone": "string",
  "must_answer_topics": ["topic1", "topic2", ...],
  "must_refuse_topics": ["topic1", "topic2", ...],
  "document_summary": "string",
  "clarifying_questions": ["question1", ..., "questionN"]  // at most 5 questions
}
"""

INTAKE_USER_TEMPLATE = """\
USER BRIEF:
{brief}

DOCUMENT FOLDER CONTENTS (first 3000 chars per document):
{doc_previews}

Based on the brief and documents, analyse:
1. What is the scope of this agent? (What should it do?)
2. Who is the target audience?
3. What tone should it have?
4. What specific topics MUST it be able to answer?
5. What topics MUST it refuse (out of scope)?
6. What do the documents actually cover?
7. What are the top {max_questions} clarifying questions you'd ask the requester?

Output ONLY the JSON object. No explanation, no markdown.
"""


class IntakeInterviewer:
    """
    Stage 1: Reads a brief + documents, asks ≤5 questions, produces RequirementsDoc.
    
    Usage:
        interviewer = IntakeInterviewer(llm_client)
        requirements = interviewer.run(brief="...", doc_folder=Path("./docs"))
    """

    def __init__(
        self,
        llm_client: LLMClient,
        max_questions: int = 5,
        interactive: bool = True,
    ) -> None:
        self._llm = llm_client
        self._max_questions = max_questions
        self._interactive = interactive

    def run(
        self,
        brief: str,
        doc_folder: Path,
        provided_answers: list[str] | None = None,
    ) -> RequirementsDoc:
        """
        Execute the intake interview.
        
        Args:
            brief: One-paragraph description of what the agent should do.
            doc_folder: Path to the folder of documents.
            provided_answers: Pre-supplied answers (for non-interactive/test mode).
        
        Returns:
            RequirementsDoc with all fields populated.
        """
        console.print(Panel("[bold cyan]Stage 1: Intake Interviewer[/bold cyan]"))
        logger.info("Starting intake for brief: %s", brief[:100])

        # Load and preview documents
        docs = load_documents(doc_folder)
        doc_previews = self._build_doc_previews(docs)

        # First LLM pass: analyse brief and generate questions
        analysis = self._analyse_brief(brief, doc_previews)
        questions = analysis.get("clarifying_questions", [])[:self._max_questions]

        # Conduct the interview (CLI dialogue)
        answers = self._conduct_interview(questions, provided_answers)

        # Second LLM pass: produce final requirements with answers incorporated
        requirements = self._produce_requirements(
            brief=brief,
            doc_previews=doc_previews,
            analysis=analysis,
            questions=questions,
            answers=answers,
        )

        console.print(
            Panel(
                f"[green]Requirements complete![/green]\n"
                f"Scope: {requirements.scope[:80]}...\n"
                f"Must-answer topics: {len(requirements.must_answer_topics)}\n"
                f"Must-refuse topics: {len(requirements.must_refuse_topics)}",
                title="Stage 1 Complete",
            )
        )
        return requirements

    def _build_doc_previews(self, docs: list) -> str:
        """Create a compact preview of each document for the LLM."""
        seen_sources: set[str] = set()
        previews: list[str] = []
        for doc in docs:
            source = doc.metadata.get("source", "unknown")
            if source in seen_sources:
                continue
            seen_sources.add(source)
            preview = doc.text[:600].replace("\n", " ")
            previews.append(f"=== {source} ===\n{preview}")
        return "\n\n".join(previews[:8])  # max 8 source files

    def _analyse_brief(self, brief: str, doc_previews: str) -> dict:
        """Call LLM to analyse the brief and generate clarifying questions."""
        prompt = INTAKE_USER_TEMPLATE.format(
            brief=brief,
            doc_previews=doc_previews,
            max_questions=self._max_questions,
        )
        response = self._llm.complete(
            prompt=prompt,
            system=INTAKE_SYSTEM_PROMPT,
            stage="intake_analysis",
            json_mode=True,
            max_tokens=1500,
        )
        try:
            return json.loads(response.content)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse intake JSON: %s\nRaw: %s", exc, response.content[:200])
            # Fallback: return minimal structure
            return {
                "scope": "General assistant",
                "audience": "End users",
                "tone": "Professional",
                "must_answer_topics": ["General questions"],
                "must_refuse_topics": ["Off-topic questions"],
                "document_summary": "Documents loaded but analysis failed.",
                "clarifying_questions": [],
            }

    def _conduct_interview(
        self,
        questions: list[str],
        provided_answers: list[str] | None,
    ) -> list[str]:
        """Ask the user the clarifying questions and collect answers."""
        if not questions:
            return []

        answers: list[str] = []

        if not self._interactive or provided_answers is not None:
            # Non-interactive mode: use provided answers or skip
            if provided_answers:
                return list(provided_answers[:len(questions)])
            return ["[Not provided]"] * len(questions)

        console.print("\n[bold yellow]Clarifying Questions[/bold yellow]")
        console.print(f"I have {len(questions)} question(s) to refine the requirements.\n")

        for i, question in enumerate(questions, 1):
            console.print(f"[bold]{i}. {question}[/bold]")
            answer = Prompt.ask("[dim]Your answer[/dim]", default="[No answer]")
            answers.append(answer)
            console.print()

        return answers

    def _produce_requirements(
        self,
        brief: str,
        doc_previews: str,
        analysis: dict,
        questions: list[str],
        answers: list[str],
    ) -> RequirementsDoc:
        """Produce the final RequirementsDoc incorporating interview answers."""
        # Build Q&A context
        qa_context = "\n".join(
            f"Q{i+1}: {q}\nA{i+1}: {a}"
            for i, (q, a) in enumerate(zip(questions, answers))
        )

        final_prompt = f"""\
Original Brief: {brief}

Initial Analysis:
- Scope: {analysis.get('scope', '')}
- Audience: {analysis.get('audience', '')}
- Tone: {analysis.get('tone', '')}
- Must-answer topics: {analysis.get('must_answer_topics', [])}
- Must-refuse topics: {analysis.get('must_refuse_topics', [])}
- Document summary: {analysis.get('document_summary', '')}

Clarification Interview:
{qa_context if qa_context else "No questions asked."}

Now produce the FINAL requirements JSON incorporating the interview answers.
Output ONLY valid JSON with keys: scope, audience, tone, must_answer_topics (list),
must_refuse_topics (list), document_summary.
No markdown, no explanation.
"""
        response = self._llm.complete(
            prompt=final_prompt,
            system=INTAKE_SYSTEM_PROMPT,
            stage="intake_finalise",
            json_mode=True,
            max_tokens=1000,
        )

        try:
            data = json.loads(response.content)
        except json.JSONDecodeError:
            data = analysis  # fallback to initial analysis

        return RequirementsDoc(
            brief=brief,
            scope=data.get("scope", analysis.get("scope", "")),
            audience=data.get("audience", analysis.get("audience", "")),
            tone=data.get("tone", analysis.get("tone", "")),
            must_answer_topics=data.get("must_answer_topics", analysis.get("must_answer_topics", [])),
            must_refuse_topics=data.get("must_refuse_topics", analysis.get("must_refuse_topics", [])),
            document_summary=data.get("document_summary", analysis.get("document_summary", "")),
            clarifications=[f"Q: {q}\nA: {a}" for q, a in zip(questions, answers)],
        )

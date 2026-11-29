"""
forge/stages/eval_generator.py
--------------------------------
Stage 4: Eval Set Generator
Auto-creates 20+ test cases from documents:
  - Answerable questions (with expected grounding + key facts)
  - Out-of-scope questions (must be refused)
  - Edge cases (ambiguous, multi-document)

Generation prompts are committed (tracked) for reproducibility.
"""
from __future__ import annotations

import hashlib
import json
import logging
import uuid

from forge.llm_client import LLMClient
from forge.models import (
    AgentDefinition,
    EvalCase,
    EvalCaseType,
    EvalSet,
    RequirementsDoc,
)
from forge.retrieval.document_loader import RawDocument

logger = logging.getLogger(__name__)

# ── Generation prompts (committed for traceability) ───────────────────────────

EVAL_GEN_SYSTEM = """\
You are a senior QA engineer specialising in RAG (retrieval-augmented generation) systems.
Your job: generate a diverse, rigorous test suite for an AI agent.

The test suite must include:
1. ANSWERABLE questions: specific questions whose answers ARE in the documents
2. REFUSED questions: questions the agent must DECLINE (out of scope)  
3. EDGE cases: ambiguous phrasing, questions needing information from 2+ documents,
   or borderline cases the agent should handle carefully

For every ANSWERABLE case, you MUST provide:
- The expected answer (key facts that must appear)
- Which source document contains the answer
- 2-5 key_facts that MUST be present in a correct response

Output ONLY valid JSON. Schema:
{
  "cases": [
    {
      "case_id": "unique string",
      "case_type": "ANSWERABLE" | "REFUSED" | "EDGE",
      "question": "...",
      "expected_answer": "...",
      "expected_refusal": false/true,
      "source_documents": ["filename.pdf", ...],
      "key_facts": ["fact1", "fact2", ...],
      "is_multi_document": false/true
    },
    ...
  ]
}
"""

EVAL_GEN_USER_TEMPLATE = """\
AGENT DESCRIPTION: {description}
AGENT SCOPE: {scope}
MUST-ANSWER TOPICS: {must_answer}
MUST-REFUSE TOPICS: {must_refuse}
TONE: {tone}

DOCUMENT CORPUS (use this to generate accurate test questions):
{corpus}

Generate EXACTLY {target_count} test cases:
- {answerable_count} ANSWERABLE cases: questions with clear answers in the documents above
- {refused_count} REFUSED cases: questions outside the agent's scope that it must decline
- {edge_count} EDGE cases: ambiguous, multi-document, or borderline questions

IMPORTANT:
- Every ANSWERABLE case must have key_facts extracted verbatim (or near-verbatim) from the documents
- Every REFUSED case must have expected_refusal=true
- At least 2 EDGE cases should require information from multiple documents (is_multi_document=true)
- Questions must be realistic — things a real user would actually ask
- Output ONLY the JSON object with the "cases" array.
"""

# Target distribution
TARGET_TOTAL = 25
TARGET_ANSWERABLE = 14
TARGET_REFUSED = 6
TARGET_EDGE = 5


class EvalGenerator:
    """
    Stage 4: Auto-generates a comprehensive eval set from documents.
    
    Guarantees:
    - ≥20 cases total
    - All three case types present (ANSWERABLE, REFUSED, EDGE)
    - Each ANSWERABLE case has source document + key facts
    - Generation prompts are hashed and tracked
    """

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def generate(
        self,
        agent_def: AgentDefinition,
        requirements: RequirementsDoc,
        chunks: list[RawDocument],
    ) -> EvalSet:
        """
        Generate the full eval set.
        
        Args:
            agent_def: The generated agent definition.
            requirements: Structured requirements.
            chunks: Document chunks for context.
        
        Returns:
            EvalSet with ≥20 cases.
        
        Raises:
            ValueError: If minimum coverage not achieved after retries.
        """
        logger.info("Generating eval set for agent: %s", agent_def.name)

        corpus = self._build_corpus_for_eval(chunks)
        prompt = EVAL_GEN_USER_TEMPLATE.format(
            description=agent_def.description,
            scope=requirements.scope,
            must_answer=", ".join(requirements.must_answer_topics),
            must_refuse=", ".join(requirements.must_refuse_topics),
            tone=requirements.tone,
            corpus=corpus,
            target_count=TARGET_TOTAL,
            answerable_count=TARGET_ANSWERABLE,
            refused_count=TARGET_REFUSED,
            edge_count=TARGET_EDGE,
        )

        # Track the generation prompt hash
        prompt_hash = hashlib.sha256(
            (EVAL_GEN_SYSTEM + prompt).encode()
        ).hexdigest()[:16]

        response = self._llm.complete(
            prompt=prompt,
            system=EVAL_GEN_SYSTEM,
            stage="eval_generator",
            json_mode=True,
            max_tokens=4000,
            temperature=0.6,  # more creative for diverse cases
        )

        cases = self._parse_cases(response.content)

        # If we got fewer than 20 cases, generate supplemental ones
        if len(cases) < 20:
            logger.warning(
                "Only %d cases generated; supplementing...", len(cases)
            )
            cases.extend(
                self._generate_supplemental_cases(
                    requirements, chunks, 20 - len(cases)
                )
            )

        eval_set = EvalSet(
            agent_name=agent_def.name,
            cases=cases,
            generation_prompt_hash=prompt_hash,
        )

        # Hard assertion: fail fast if minimum not met
        assert eval_set.has_minimum_coverage(), (
            f"Eval set does not meet minimum coverage! "
            f"Got {len(eval_set.cases)} cases, types: "
            f"{set(c.case_type for c in eval_set.cases)}"
        )

        logger.info(
            "Eval set generated: %d cases (%s)",
            len(eval_set.cases),
            {t.value: sum(1 for c in eval_set.cases if c.case_type == t) for t in EvalCaseType},
        )
        return eval_set

    def _build_corpus_for_eval(self, chunks: list[RawDocument], max_chars: int = 5000) -> str:
        """Build a rich corpus sample covering all source documents."""
        seen_sources: set[str] = set()
        sections: list[str] = []
        total = 0

        for chunk in chunks:
            source = chunk.metadata.get("source", "?")
            header = f"\n=== {source} ===\n" if source not in seen_sources else ""
            seen_sources.add(source)
            text = header + chunk.text[:600]
            sections.append(text)
            total += len(text)
            if total >= max_chars:
                break

        return "\n".join(sections)

    def _parse_cases(self, content: str) -> list[EvalCase]:
        """Parse LLM JSON output into EvalCase list."""
        try:
            data = json.loads(content)
            raw_cases = data.get("cases", [])
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse eval cases: %s", exc)
            return []

        cases: list[EvalCase] = []
        for i, raw in enumerate(raw_cases):
            try:
                case_type_str = raw.get("case_type", "ANSWERABLE").upper()
                case_type = EvalCaseType(case_type_str)
            except ValueError:
                case_type = EvalCaseType.ANSWERABLE

            case_id = raw.get("case_id", f"case_{i:03d}_{uuid.uuid4().hex[:6]}")

            cases.append(
                EvalCase(
                    case_id=case_id,
                    case_type=case_type,
                    question=raw.get("question", ""),
                    expected_answer=raw.get("expected_answer", ""),
                    expected_refusal=bool(raw.get("expected_refusal", False)),
                    source_documents=raw.get("source_documents", []),
                    key_facts=raw.get("key_facts", []),
                    is_multi_document=bool(raw.get("is_multi_document", False)),
                )
            )

        return cases

    def _generate_supplemental_cases(
        self,
        requirements: RequirementsDoc,
        chunks: list[RawDocument],
        needed: int,
    ) -> list[EvalCase]:
        """Generate additional cases to meet minimum of 20."""
        supplement_prompt = f"""\
Generate exactly {needed} additional test cases for an agent about: {requirements.scope}.
Must include at least one REFUSED case and one EDGE case.

Topics agent can answer: {', '.join(requirements.must_answer_topics[:5])}
Topics to refuse: {', '.join(requirements.must_refuse_topics[:3])}

Output ONLY JSON: {{"cases": [...]}}
Each case: case_id, case_type, question, expected_answer, expected_refusal, source_documents, key_facts, is_multi_document
"""
        response = self._llm.complete(
            prompt=supplement_prompt,
            system=EVAL_GEN_SYSTEM,
            stage="eval_supplement",
            json_mode=True,
            max_tokens=2000,
            temperature=0.7,
        )
        return self._parse_cases(response.content)

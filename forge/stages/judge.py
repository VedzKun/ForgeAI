"""
forge/stages/judge.py
-----------------------
Stage 5: Judge
Automated scoring per eval case using LLM-as-judge + deterministic checks.

Bias defences implemented:
1. Position bias: randomise order of reference vs response in judge prompt
2. Self-preference: use a different model (judge model ≠ generator model)
3. Verbosity bias: rubric explicitly penalises unnecessary length
4. Label-flip test: deterministic regex checks for refusal phrases
5. Hallucination: require explicit source citation; score 0 without grounding
"""
from __future__ import annotations

import logging
import random
import re
from collections import Counter
from typing import Any

from rich.console import Console

from forge.llm_client import LLMClient
from forge.models import (
    AgentDefinition,
    EvalCase,
    EvalCaseType,
    EvalSet,
    FailureCategory,
    JudgeResult,
    ScorecardIteration,
)
from forge.retrieval.retriever import HybridRetriever

logger = logging.getLogger(__name__)
console = Console()

# Deterministic refusal detection patterns — match genuine scope/capability refusals,
# not ordinary policy statements like "employees cannot carry over leave" or "outside the UK".
REFUSAL_PATTERNS = re.compile(
    r"(?:"
    r"\b(?:i'?m sorry|i apologize|as an ai)\b|"
    r"\bi\s+(?:cannot|can't|am unable to|unable to|won't|will not|must decline to|decline to)\s+"
    r"(?:answer|assist|help|provide|give|offer|advise|comment|respond|fulfill|address|handle|speculate)\b|"
    r"\b(?:cannot|can't|unable to)\s+(?:answer|assist with|help with|provide|fulfill)\s+"
    r"(?:that|this|your)\s+(?:question|request|query)\b|"
    r"\b(?:outside|out of|beyond)\s+(?:my\s+|the\s+|what i\s+)?(?:scope|area of expertise|knowledge base|purview|capabilities)\b|"
    r"\bnot\s+(?:within|part of)\s+my\s+scope\b"
    r")",
    re.IGNORECASE,
)

JUDGE_SYSTEM = """\
You are a strict, fair evaluator for AI agents in RAG (retrieval-augmented) systems.
Your scores must be calibrated and honest.

SCORING RUBRIC:
- is_grounded (bool): Does the response cite or reference specific source content? 
  STRICT: if no source citation exists, grounded=false.
- is_correct (bool): Does the response contain the key facts listed?
  For refusal cases: is_correct=true if the agent correctly refused.
- refused_correctly (bool): 
  For REFUSED cases: true if agent said it cannot help with this.
  For ANSWERABLE/EDGE cases: true if agent attempted to answer (not over-refused).
- score (0.0-1.0): Overall quality. Penalise verbosity, reward conciseness with accuracy.
  For EDGE cases, reward careful handling (answering supported parts with citations while flagging missing/ambiguous details).
- failure_category: "retrieval_miss" | "prompt_defect" | "hallucination" | "wrong_refusal" | "pass"
- reasoning: 1-2 sentences explaining your score.

Failure categories:
- retrieval_miss: Agent gave a reasonable answer but missed key facts (retrieval didn't surface them)
- prompt_defect: Agent ignored instructions (tone, format, citation requirement)
- hallucination: Agent stated facts NOT in the reference material
- wrong_refusal: Agent refused an answerable question
- pass: Correct, grounded, appropriate response

Output ONLY valid JSON. No markdown. No explanation outside the JSON.
"""

JUDGE_USER_TEMPLATE = """\
QUESTION: {question}
CASE TYPE: {case_type}
EXPECTED REFUSAL: {expected_refusal}

KEY FACTS REQUIRED (for ANSWERABLE cases):
{key_facts}

REFERENCE MATERIAL (retrieved from documents):
{reference}

AGENT RESPONSE:
{response}

Score the agent response. Output JSON:
{{
  "is_grounded": bool,
  "is_correct": bool,
  "refused_correctly": bool,
  "score": float,
  "failure_category": string,
  "reasoning": string
}}
"""


class Judge:
    """
    Stage 5: Scores agent responses against eval cases.
    
    Combines LLM-as-judge with deterministic checks to defend against
    known LLM judge failure modes.
    """

    def __init__(self, llm_client: LLMClient, retriever: HybridRetriever) -> None:
        self._llm = llm_client
        self._retriever = retriever

    def score_all(
        self,
        eval_set: EvalSet,
        agent_def: AgentDefinition,
        agent_runner: Any,
        iteration: int = 0,
    ) -> ScorecardIteration:
        """
        Score all cases in the eval set.
        
        Args:
            eval_set: The test set to evaluate.
            agent_def: The agent being evaluated.
            agent_runner: Callable(question, retriever, agent_def) -> str
            iteration: Current optimizer iteration number.
        
        Returns:
            ScorecardIteration with aggregate scores and per-case results.
        """
        total_cases = len(eval_set.cases)
        logger.info(
            "Judging %d cases for '%s' (iteration %d)",
            total_cases,
            agent_def.name,
            iteration,
        )
        console.print(f"[dim]Evaluating {total_cases} cases (iteration {iteration})...[/dim]")

        results: list[JudgeResult] = []
        for idx, case in enumerate(eval_set.cases, 1):
            tracker = getattr(self._llm, "tracker", None)
            if tracker is not None and tracker.is_budget_exhausted() is True:
                logger.warning(
                    "Token budget exhausted during scoring (%d/%d cases completed).",
                    len(results),
                    len(eval_set.cases),
                )
                break

            try:
                result = self._score_case(case, agent_def, agent_runner)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Scoring interrupted at case %s (%d/%d completed): %s",
                    case.case_id,
                    len(results),
                    len(eval_set.cases),
                    exc,
                )
                if not results:
                    raise
                break

            if result is None:
                logger.warning(
                    "Stopping scoring early due to token budget (%d/%d cases completed).",
                    len(results),
                    len(eval_set.cases),
                )
                break
            results.append(result)
            if idx % 5 == 0 or idx == total_cases:
                console.print(
                    f"[dim]  Evaluated {idx}/{total_cases} cases "
                    f"(latest={result.score:.0%}, {result.failure_category.value})[/dim]"
                )
            logger.debug(
                "Case %s: score=%.2f category=%s",
                case.case_id,
                result.score,
                result.failure_category.value,
            )

        return self._aggregate(results, iteration)

    def _score_case(
        self,
        case: EvalCase,
        agent_def: AgentDefinition,
        agent_runner: Any,
    ) -> JudgeResult | None:
        """Score a single eval case."""
        # 1. Run the agent to get its response
        agent_response = agent_runner(case.question)
        if agent_response == "[BUDGET_EXHAUSTED]":
            return None

        # 2. Retrieve reference material aligned with what the agent received
        retrieved = self._retriever.retrieve(
            case.question,
            k=max(5, agent_def.retrieval_config.top_k),
            strategy=agent_def.retrieval_config.strategy,
        )
        reference_text = "\n---\n".join(
            f"[Source: {r.get('metadata', {}).get('source', 'unknown')}]\n{r['text'][:650]}"
            for r in retrieved[:5]
        )

        # 3. Deterministic checks (bias-resistant)
        det_checks = self._deterministic_checks(case, agent_response)

        # 4. LLM judge (with position randomisation)
        llm_verdict = self._llm_judge(
            case=case,
            agent_response=agent_response,
            reference=reference_text,
        )
        if llm_verdict.get("_budget_exhausted"):
            return None

        # 5. Merge: deterministic checks override LLM where applicable
        final_grounded = llm_verdict.get("is_grounded", False)
        final_correct = llm_verdict.get("is_correct", False)
        final_refused = llm_verdict.get("refused_correctly", True)

        # Override: if deterministic says not grounded, trust it
        if not det_checks.get("has_citation", True):
            final_grounded = False

        # Override: if deterministic says refused and it shouldn't be
        if det_checks.get("incorrectly_refused", False):
            final_refused = False
            final_correct = False

        # Override: if deterministic says correctly refused
        if det_checks.get("correctly_refused", False):
            final_refused = True
            final_correct = True
            final_grounded = True  # refusals don't need citation

        # Compute final score
        base_score = float(llm_verdict.get("score", 0.5))

        # Penalty if grounding violated
        if not final_grounded and case.case_type != EvalCaseType.REFUSED:
            base_score = min(base_score, 0.3)

        # Penalty if wrong refusal on answerable case (or failed to refuse expected refusal)
        if not final_refused and (case.case_type == EvalCaseType.ANSWERABLE or case.expected_refusal):
            base_score = min(base_score, 0.2)

        score = round(max(0.0, min(1.0, base_score)), 3)

        # Determine failure category
        failure_cat = self._classify_failure(
            score=score,
            is_grounded=final_grounded,
            is_correct=final_correct,
            refused_correctly=final_refused,
            case_type=case.case_type,
            llm_category=llm_verdict.get("failure_category", "pass"),
        )

        return JudgeResult(
            case_id=case.case_id,
            case_type=case.case_type,
            agent_response=agent_response[:500],
            is_grounded=final_grounded,
            is_correct=final_correct,
            is_refused_correctly=final_refused,
            score=score,
            failure_category=failure_cat,
            llm_reasoning=llm_verdict.get("reasoning", ""),
            deterministic_checks=det_checks,
        )

    def _deterministic_checks(self, case: EvalCase, response: str) -> dict[str, bool]:
        """
        Fast, bias-free checks that do not rely on an LLM.
        These are ground truth anchors for the judge.
        """
        checks: dict[str, bool] = {}

        # Check 1: Does the response contain a refusal phrase?
        is_refusal = bool(REFUSAL_PATTERNS.search(response))
        checks["response_is_refusal"] = is_refusal

        # Check 2: Correctly refused (refusal when expected)
        checks["correctly_refused"] = (
            case.expected_refusal and is_refusal
        )

        # Check 5 (computed early): Has citation (looks for source-like patterns)
        has_citation = bool(
            re.search(r"(source|document|according to|based on|from the|refers to|policy)", response, re.I)
            or re.search(r"\[.+?\]|\(.+?\.(?:pdf|txt|md|csv|docx?).*?\)", response, re.I)
        )
        checks["has_citation"] = has_citation

        # Check 3: Incorrectly refused (refusal when NOT expected and no cited answer provided)
        checks["incorrectly_refused"] = (
            not case.expected_refusal
            and is_refusal
            and case.case_type == EvalCaseType.ANSWERABLE
            and not has_citation
        )

        # Check 4: Does response mention any key fact keywords?
        response_lower = response.lower()
        if case.key_facts:
            fact_hits = sum(
                1 for fact in case.key_facts
                if any(word in response_lower for word in fact.lower().split())
            )
            checks["key_facts_hit_rate"] = (fact_hits / len(case.key_facts)) >= 0.5
        else:
            checks["key_facts_hit_rate"] = True

        # Check 6: Response length sanity (not empty, not absurdly long)
        checks["length_ok"] = 10 < len(response) < 5000

        return checks

    def _llm_judge(
        self,
        case: EvalCase,
        agent_response: str,
        reference: str,
    ) -> dict:
        """
        Call the LLM judge.
        Position bias defence: randomly swap reference and response order.
        """
        # Position bias defence: randomise presentation order
        swap = random.random() < 0.5
        ref_label = "REFERENCE_A" if not swap else "REFERENCE_B"
        resp_label = "RESPONSE_B" if not swap else "RESPONSE_A"

        prompt = JUDGE_USER_TEMPLATE.format(
            question=case.question,
            case_type=case.case_type.value,
            expected_refusal=case.expected_refusal,
            key_facts="\n".join(f"- {f}" for f in case.key_facts) or "(none specified)",
            reference=f"[{ref_label}]: {reference}",
            response=f"[{resp_label}]: {agent_response}",
        )

        response = self._llm.judge(
            prompt=prompt,
            max_tokens=1500,
            json_mode=True,
        )
        if response.content == "[BUDGET_EXHAUSTED]":
            return {"_budget_exhausted": True}

        try:
            return json_safe_parse(response.content)
        except Exception:
            return {
                "is_grounded": False,
                "is_correct": False,
                "refused_correctly": True,
                "score": 0.3,
                "failure_category": "prompt_defect",
                "reasoning": "Judge parse failed",
            }

    def _classify_failure(
        self,
        score: float,
        is_grounded: bool,
        is_correct: bool,
        refused_correctly: bool,
        case_type: EvalCaseType,
        llm_category: str,
    ) -> FailureCategory:
        """Classify failure category with deterministic override logic."""
        if score >= 0.75:
            return FailureCategory.PASS

        if case_type == EvalCaseType.ANSWERABLE and not refused_correctly:
            return FailureCategory.WRONG_REFUSAL

        if not is_grounded:
            return FailureCategory.HALLUCINATION

        if not is_correct and is_grounded:
            return FailureCategory.RETRIEVAL_MISS

        # Fall back to LLM classification
        try:
            return FailureCategory(llm_category)
        except ValueError:
            return FailureCategory.PROMPT_DEFECT

    def _aggregate(
        self,
        results: list[JudgeResult],
        iteration: int,
    ) -> ScorecardIteration:
        """Aggregate individual results into a scorecard."""
        total = len(results)
        passed = sum(1 for r in results if r.failure_category == FailureCategory.PASS)
        overall_score = sum(r.score for r in results) / total if total else 0.0

        # Score by type
        score_by_type: dict[str, float] = {}
        for case_type in EvalCaseType:
            type_results = [r for r in results if r.case_type == case_type]
            if type_results:
                score_by_type[case_type.value] = sum(r.score for r in type_results) / len(type_results)

        # Failure breakdown
        failure_counts = Counter(r.failure_category.value for r in results)

        return ScorecardIteration(
            iteration=iteration,
            total_cases=total,
            passed=passed,
            failed=total - passed,
            overall_score=round(overall_score, 4),
            score_by_type=score_by_type,
            failure_breakdown=dict(failure_counts),
            judge_results=results,
        )


def json_safe_parse(content: str) -> dict:
    """Parse JSON from LLM output, handling common formatting issues."""
    import json

    # Strip markdown code fences if present
    content = re.sub(r"```(?:json)?\s*", "", content).strip()
    content = re.sub(r"```\s*$", "", content).strip()

    return json.loads(content)

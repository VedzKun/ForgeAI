"""
forge/stages/generator.py
--------------------------
Stage 3: Agent Generator
Produces a complete, declarative AgentDefinition from requirements + documents.
Includes system prompt, retrieval config, tool selection, and output contract.
"""
from __future__ import annotations

import json
import logging

from forge.llm_client import LLMClient
from forge.models import (
    AgentDefinition,
    OutputContract,
    RequirementsDoc,
    RetrievalConfig,
)
from forge.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

GENERATOR_SYSTEM = """\
You are an expert AI agent architect for ForgeAI.
Your job: create a production-quality system prompt for a retrieval-augmented AI agent.

The agent you design will:
1. Answer questions using ONLY the provided documents (never hallucinate)
2. Refuse out-of-scope questions politely but firmly
3. Cite the source document for every factual claim
4. Follow the output contract strictly

Output ONLY valid JSON. No markdown. Schema:
{
  "agent_name": "string (short, slug-friendly)",
  "agent_description": "string (1-2 sentences describing the agent)",
  "system_prompt": "string (the full system prompt for the agent)",
  "retrieval_strategy": "mmr" | "similarity" | "hybrid",
  "chunk_size": integer (256-1024),
  "top_k": integer (3-10),
  "max_response_tokens": integer (200-800),
  "must_cite_sources": true/false,
  "response_format": "markdown" | "plain"
}
"""

GENERATOR_USER_TEMPLATE = """\
REQUIREMENTS DOCUMENT:
- Scope: {scope}
- Audience: {audience}  
- Tone: {tone}
- Must-answer topics: {must_answer}
- Must-refuse topics: {must_refuse}
- Document summary: {doc_summary}

AVAILABLE TOOLS: {available_tools}
TOOL SELECTION RULES: Attach only tools the brief actually needs. An HR agent does NOT need a weather tool. A procurement agent might need CSV lookup and calculator.

DOCUMENT CORPUS SAMPLE:
{doc_sample}

Design a complete agent for this use case. The system prompt must:
1. State who the agent is and what it does
2. List what it CAN and CANNOT answer
3. Require citation of source documents
4. Have clear refusal language for out-of-scope
5. Match the audience's reading level and tone
6. Be complete enough that a junior engineer could hand it to an LLM and it would work

Output ONLY the JSON object.
"""


class AgentGenerator:
    """
    Stage 3: Generates a complete AgentDefinition from requirements.
    """

    def __init__(self, llm_client: LLMClient, tool_registry: ToolRegistry) -> None:
        self._llm = llm_client
        self._registry = tool_registry

    def generate(
        self,
        requirements: RequirementsDoc,
        doc_sample: str,
        document_paths: list[str],
    ) -> AgentDefinition:
        """
        Generate an AgentDefinition.
        
        Args:
            requirements: Structured requirements from Stage 1.
            doc_sample: Sample text from documents (for context).
            document_paths: Paths to source documents.
        
        Returns:
            AgentDefinition ready for retrieval and running.
        """
        logger.info("Generating agent for scope: %s", requirements.scope[:60])

        # Pre-select candidate tools
        candidate_tools = self._registry.select_tools(requirements)
        available_tools_desc = self._registry.describe_tools(candidate_tools)

        prompt = GENERATOR_USER_TEMPLATE.format(
            scope=requirements.scope,
            audience=requirements.audience,
            tone=requirements.tone,
            must_answer=", ".join(requirements.must_answer_topics),
            must_refuse=", ".join(requirements.must_refuse_topics),
            doc_summary=requirements.document_summary,
            available_tools=available_tools_desc,
            doc_sample=doc_sample[:2000],
        )

        response = self._llm.complete(
            prompt=prompt,
            system=GENERATOR_SYSTEM,
            stage="generator",
            json_mode=True,
            max_tokens=3000,
            temperature=0.4,
        )

        agent_def = self._parse_definition(
            response.content,
            requirements,
            candidate_tools,
            document_paths,
        )

        logger.info(
            "Agent generated: '%s' | tools=%s | prompt_len=%d",
            agent_def.name,
            agent_def.selected_tools,
            len(agent_def.system_prompt),
        )
        return agent_def

    def _parse_definition(
        self,
        content: str,
        requirements: RequirementsDoc,
        candidate_tools: list[str],
        document_paths: list[str],
    ) -> AgentDefinition:
        """Parse the LLM JSON output into a typed AgentDefinition."""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("Failed to parse generator JSON: %s", exc)
            data = {}

        name = data.get("agent_name", "forgeai-agent").replace(" ", "-").lower()
        description = data.get("agent_description", requirements.scope)
        system_prompt = data.get("system_prompt", self._fallback_prompt(requirements))

        # Retrieval config (ensure sufficient baseline recall)
        retrieval = RetrievalConfig(
            chunk_size=int(data.get("chunk_size", 512)),
            chunk_overlap=64,
            top_k=max(5, int(data.get("top_k", 5))),
            strategy=data.get("retrieval_strategy", "hybrid"),
        )

        # Output contract
        contract = OutputContract(
            max_response_tokens=max(450, int(data.get("max_response_tokens", 500))),
            must_cite_sources=bool(data.get("must_cite_sources", True)),
            refuse_out_of_scope=True,
            response_format=data.get("response_format", "markdown"),
        )

        return AgentDefinition(
            name=name,
            description=description,
            system_prompt=system_prompt,
            retrieval_config=retrieval,
            selected_tools=candidate_tools,
            output_contract=contract,
            document_paths=document_paths,
        )

    def _fallback_prompt(self, requirements: RequirementsDoc) -> str:
        """Minimal system prompt if LLM output fails."""
        topics = ", ".join(requirements.must_answer_topics[:5])
        refuse_topics = ", ".join(requirements.must_refuse_topics[:5])
        return f"""\
You are a helpful AI assistant with knowledge of: {topics}.

INSTRUCTIONS:
- Answer questions using ONLY the provided document context.
- Always cite the source document for factual claims.
- If you cannot find the answer in the documents, say so explicitly.
- Do NOT answer questions about: {refuse_topics}.
- Tone: {requirements.tone}.
- Audience: {requirements.audience}.

You MUST refuse any question outside your defined scope with:
"I'm sorry, that topic is outside my area of expertise. I can help with [topics]."
"""

    def apply_targeted_fix(
        self,
        agent_def: AgentDefinition,
        failure_category: str,
        failing_cases: list[str],
        iteration: int,
    ) -> tuple[AgentDefinition, str, str]:
        """
        Apply a targeted fix to the agent definition based on failure category.
        Used by the Critic-Optimizer Loop (Stage 6).
        
        Returns:
            (updated_definition, change_description, change_rationale)
        """
        logger.info(
            "Applying fix for category '%s' (iteration %d)", failure_category, iteration
        )

        fix_prompt = f"""\
You are fixing a system prompt for an AI agent.

CURRENT SYSTEM PROMPT:
{agent_def.system_prompt}

FAILURE CATEGORY: {failure_category}
FAILING CASES:
{chr(10).join(f'- {c}' for c in failing_cases[:5])}

Apply a targeted fix to address the failure category. Rules:
- retrieval_miss: Make the agent thoroughly inspect and synthesize ALL provided context chunks (including numbers, caps, exceptions, and dates) and avoid omitting details from secondary chunks.
- prompt_defect: Clarify formatting, mandatory source citations (Source: filename), tone, and instructions for the failing topic; for partial/ambiguous questions, answer supported parts and note gaps.
- hallucination: Strictly forbid stating any number, rule, or fact not explicitly in the retrieved context; require (Source: filename) on every claim.
- wrong_refusal: Clarify the allowed scope so the agent answers all policy/document questions supported by context and only refuses truly out-of-scope requests.

Output ONLY valid JSON:
{{
  "updated_system_prompt": "...",
  "change_description": "One sentence: what changed",
  "change_rationale": "One sentence: why this fix addresses the failures"
}}
"""
        response = self._llm.complete(
            prompt=fix_prompt,
            system="You are a precise system prompt editor. Output only valid JSON.",
            stage=f"fix_iteration_{iteration}",
            json_mode=True,
            max_tokens=2500,
            temperature=0.2,
        )

        try:
            content = response.content.strip()
            if content.startswith("```"):
                import re
                content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content).strip()
            fix_data = json.loads(content)
        except json.JSONDecodeError:
            logger.warning("Fix JSON parse failed; returning original prompt")
            return agent_def, "No change applied (parse error)", "Parse error"

        updated = agent_def.model_copy(deep=True)
        updated.system_prompt = fix_data.get("updated_system_prompt", agent_def.system_prompt)
        updated.version = agent_def.version + 1

        # Tune retrieval & output contract alongside prompt edits
        config_notes: list[str] = []
        if failure_category == "retrieval_miss":
            new_k = min(8, updated.retrieval_config.top_k + 2)
            if new_k > updated.retrieval_config.top_k:
                updated.retrieval_config.top_k = new_k
                config_notes.append(f"top_k -> {new_k}")
            if updated.retrieval_config.strategy != "hybrid":
                updated.retrieval_config.strategy = "hybrid"
                config_notes.append("strategy -> hybrid")
        elif failure_category in ("prompt_defect", "hallucination"):
            updated.output_contract.must_cite_sources = True
            if updated.output_contract.max_response_tokens < 600:
                updated.output_contract.max_response_tokens = 600
                config_notes.append("max_response_tokens -> 600")

        desc = fix_data.get("change_description", "System prompt updated")
        if config_notes:
            desc = f"{desc} ({', '.join(config_notes)})"

        return (
            updated,
            desc,
            fix_data.get("change_rationale", "Addresses failing test cases"),
        )

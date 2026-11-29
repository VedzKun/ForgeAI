"""
forge/runner/agent_runner.py
-----------------------------
Stage 8: Runnable Agent
Loads any produced AgentDefinition and runs it as a chat agent.
Can be used by both the CLI runner and the Streamlit UI.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from forge.config import settings
from forge.llm_client import LLMClient, UsageTracker
from forge.models import AgentDefinition
from forge.retrieval.chunker import chunk_documents
from forge.retrieval.document_loader import load_documents
from forge.retrieval.retriever import HybridRetriever
from forge.retrieval.vector_store import VectorStore
from forge.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

RUNNER_SYSTEM_TEMPLATE = """\
{system_prompt}

CONTEXT FROM KNOWLEDGE BASE:
{context}

TOOL RESULTS (if any):
{tool_results}

INSTRUCTIONS:
- Answer based ONLY on the context above.
- ALWAYS cite the exact document filename from the [Source: ...] header for factual claims, e.g. (Source: filename).
- If a question is partially covered in the context, answer the supported parts with citations and clearly state which specific detail is not mentioned in the documents.
- Only refuse if the request is explicitly out of scope (e.g. legal/medical/personal advice or completely unrelated topics).
- Keep the final visible answer concise (around {max_tokens} tokens or fewer).
"""


class AgentRunner:
    """
    Loads a produced AgentDefinition and runs it as a live chat agent.
    
    This is the runnable product (Stage 8). It can load ANY definition
    produced by ForgeAI and serve it without modification.
    """

    def __init__(
        self,
        agent_def: AgentDefinition,
        run_id: str,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._def = agent_def
        self._run_id = run_id
        self._llm = llm_client or LLMClient()
        self._retriever: HybridRetriever | None = None
        self._tool_registry = ToolRegistry()
        self._conversation_history: list[dict] = []
        self._indexed_chunks_count: int = 0

    @classmethod
    def from_definition_file(
        cls,
        definition_path: Path | str,
        run_id: str | None = None,
        llm_client: LLMClient | None = None,
    ) -> "AgentRunner":
        """Load a runner directly from a saved agent definition JSON file."""
        agent_def = AgentDefinition.from_json(definition_path)
        run_id = run_id or f"runner-{agent_def.name}"
        return cls(agent_def, run_id, llm_client=llm_client)

    def initialize(self) -> None:
        """
        Load and index documents; initialise retrieval.
        Call once before chat().
        """
        logger.info("Initialising AgentRunner for '%s'", self._def.name)

        # Load documents from the paths recorded in the definition
        all_docs = []
        csv_paths: list[str] = []
        for doc_path in self._def.document_paths:
            p = Path(doc_path)
            if not p.exists() and not p.is_absolute():
                candidate = settings.project_root / p
                if candidate.exists():
                    p = candidate
            if p.is_dir():
                all_docs.extend(load_documents(p))
                for f in p.glob("*.csv"):
                    csv_paths.append(str(f))
            elif p.is_file():
                from forge.retrieval.document_loader import _load_file
                all_docs.extend(_load_file(p))
                if p.suffix.lower() == ".csv":
                    csv_paths.append(str(p))

        if csv_paths and "csv_lookup" in self._def.selected_tools:
            self._tool_registry.set_csv_path(csv_paths[0])

        if not all_docs:
            logger.warning("No documents found for agent '%s'", self._def.name)
            # Create minimal retriever with empty corpus
            self._retriever = None
            self._indexed_chunks_count = 0
            return

        # Chunk and index
        chunks = chunk_documents(
            all_docs,
            chunk_size=self._def.retrieval_config.chunk_size,
            chunk_overlap=self._def.retrieval_config.chunk_overlap,
        )
        vector_store = VectorStore(run_id=self._run_id)
        vector_store.index(chunks)
        self._retriever = HybridRetriever(vector_store, chunks)
        self._indexed_chunks_count = len(chunks)

        logger.info(
            "AgentRunner ready: %d chunks indexed, tools=%s",
            len(chunks),
            self._def.selected_tools,
        )

    def chat(self, user_message: str, *, use_history: bool = True) -> str:
        """
        Process a user message and return the agent's response.
        Maintains conversation history.
        """
        # 1. Retrieve context
        context = self._retrieve_context(user_message)

        # 2. Run any selected tools
        tool_results = self._run_tools(user_message)

        # 3. Build the prompt with retrieved context
        system = RUNNER_SYSTEM_TEMPLATE.format(
            system_prompt=self._def.system_prompt,
            context=context,
            tool_results=tool_results or "(none)",
            max_tokens=self._def.output_contract.max_response_tokens,
        )

        # 4. Include recent conversation turns in prompt for follow-up questions
        prompt_text = user_message
        if use_history and self._conversation_history:
            recent = self._conversation_history[-6:]
            history_lines = "\n".join(
                f"{m['role'].capitalize()}: {m['content'][:400]}" for m in recent
            )
            prompt_text = (
                f"CONVERSATION HISTORY:\n{history_lines}\n\n"
                f"CURRENT QUESTION:\n{user_message}"
            )

        # 5. Call LLM (allow reasoning-model headroom beyond target answer length)
        api_max_tokens = max(1600, self._def.output_contract.max_response_tokens * 3)
        response = self._llm.complete(
            prompt=prompt_text,
            system=system,
            stage="agent_chat",
            max_tokens=api_max_tokens,
            temperature=0.2,
        )

        answer = response.content

        # 6. Update history
        self._conversation_history.append({"role": "user", "content": user_message})
        self._conversation_history.append({"role": "assistant", "content": answer})

        return answer

    def __call__(self, question: str) -> str:
        """Make runner callable for use as agent_runner in judge (stateless per eval case)."""
        return self.chat(question, use_history=False)

    def _retrieve_context(self, query: str) -> str:
        """Retrieve relevant document chunks for a query."""
        if self._retriever is None:
            return "(No documents loaded)"

        hits = self._retriever.retrieve(
            query=query,
            k=self._def.retrieval_config.top_k,
            strategy=self._def.retrieval_config.strategy,
        )

        if not hits:
            return "(No relevant content found in documents)"

        sections = []
        total_chars = 0
        max_context_chars = 3000
        for hit in hits:
            source = hit["metadata"].get("source", "unknown")
            block = f"[Source: {source}]\n{hit['text']}"
            if total_chars + len(block) > max_context_chars and sections:
                break
            sections.append(block[:max_context_chars])
            total_chars += len(block)

        return "\n\n---\n\n".join(sections)

    def _run_tools(self, query: str) -> str:
        """Run selected tools and return their results."""
        if not self._def.selected_tools:
            return ""

        results: list[str] = []
        for tool_name in self._def.selected_tools:
            tool = self._tool_registry.get_tool(tool_name)
            if tool and tool.should_invoke(query):
                try:
                    result = tool.invoke(query)
                    results.append(f"[{tool_name}]: {result}")
                except Exception as exc:
                    logger.debug("Tool %s failed: %s", tool_name, exc)

        return "\n".join(results)

    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self._conversation_history = []


def build_runner_factory(
    doc_folder: Path,
    run_id: str,
    llm_client: LLMClient,
) -> Callable[[AgentDefinition], Callable[[str], str]]:
    """
    Returns a factory function that creates a fresh AgentRunner for each agent definition.
    Used by the Judge and CriticOptimizerLoop.
    
    The factory pre-indexes documents once and reuses the VectorStore and HybridRetriever
    across iterations (changing only the system prompt).
    """
    # Pre-load and chunk documents once
    all_docs = load_documents(doc_folder)
    chunks = chunk_documents(all_docs)
    vector_store = VectorStore(run_id=run_id)
    vector_store.index(chunks)
    retriever = HybridRetriever(vector_store, chunks)

    def factory(agent_def: AgentDefinition) -> AgentRunner:
        runner = AgentRunner(agent_def, run_id, llm_client)
        # Inject pre-built retriever (avoid re-indexing per iteration)
        runner._retriever = retriever
        return runner

    # Also expose retriever for the judge
    factory.retriever = retriever  # type: ignore[attr-defined]
    factory.chunks = chunks  # type: ignore[attr-defined]

    return factory

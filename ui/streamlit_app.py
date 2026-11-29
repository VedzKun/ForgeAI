"""
ui/streamlit_app.py
--------------------
Streamlit web UI for ForgeAI.
Provides two tabs:
  Forge — Run the pipeline on a brief + documents
  Chat  — Chat with any generated agent definition
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is in sys.path regardless of launch directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

import streamlit as st

st.set_page_config(
    page_title="ForgeAI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _sync_settings(
    *,
    groq_key: str,
    provider: str,
    generator_model: str,
    judge_model: str,
    max_iterations: int,
    token_budget: int,
) -> None:
    """Push sidebar settings into os.environ and refresh singleton Settings."""
    os.environ["FORGE_LLM_PROVIDER"] = provider
    os.environ["FORGE_GENERATOR_MODEL"] = generator_model
    os.environ["FORGE_JUDGE_MODEL"] = judge_model
    os.environ["FORGE_MAX_ITERATIONS"] = str(max_iterations)
    os.environ["FORGE_TOKEN_BUDGET"] = str(token_budget)
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    from forge.config import settings
    settings.refresh_from_env()


def _discover_saved_agents() -> dict[str, Path]:
    """Find saved agent definitions in artifacts/ and demos/."""
    found: dict[str, Path] = {}
    search_roots = [PROJECT_ROOT / "artifacts", PROJECT_ROOT / "demos"]
    for root in search_roots:
        if not root.exists():
            continue
        for fname in ("agent_definition_final.json", "agent_definition.json"):
            for p in sorted(root.rglob(fname), reverse=True):
                rel = p.relative_to(PROJECT_ROOT).as_posix()
                found[rel] = p
    return found


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚡ ForgeAI")
    st.caption("The machine that builds AI agents")
    st.divider()

    st.header("⚙️ Configuration")

    groq_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Get a free key at https://console.groq.com/keys",
    )

    provider = st.selectbox("LLM Provider", ["groq", "openai"], index=0)

    generator_model = st.selectbox(
        "Generator Model",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
        help="Model used to generate requirements, agent definitions, and eval sets",
    )

    judge_model = st.selectbox(
        "Judge Model",
        ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
        help="Model used to evaluate agent responses (kept separate from generator)",
    )

    max_iterations = st.slider("Max Optimizer Iterations", 1, 5, 3)

    token_budget = st.slider(
        "Token Budget (0 = unlimited)",
        min_value=0,
        max_value=1_500_000,
        value=600_000,
        step=100_000,
        help="Stops optimization gracefully once reached. 0 disables the cap.",
    )

    _sync_settings(
        groq_key=groq_key,
        provider=provider,
        generator_model=generator_model,
        judge_model=judge_model,
        max_iterations=max_iterations,
        token_budget=token_budget,
    )

    st.divider()
    st.caption("v0.1.0 | OceanAI Campus Recruitment")


# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_forge, tab_chat = st.tabs(["🔨 Forge an Agent", "💬 Chat with Agent"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: FORGE
# ══════════════════════════════════════════════════════════════════════════════
with tab_forge:
    st.header("🔨 Forge an Agent")
    st.markdown(
        "Provide a one-paragraph brief and upload your documents. "
        "ForgeAI will autonomously design, test, and refine a working agent."
    )

    col1, col2 = st.columns([2, 1])

    with col1:
        brief = st.text_area(
            "Agent Brief",
            height=120,
            placeholder=(
                "I need an assistant that answers HR policy questions for shore staff. "
                "It should cover leave policies, expense reimbursement, and code of conduct. "
                "It must refuse legal or medical advice."
            ),
            help="Describe what the agent should do in 1-3 sentences.",
        )

    with col2:
        uploaded_files = st.file_uploader(
            "Upload Documents",
            accept_multiple_files=True,
            type=["pdf", "txt", "csv", "md"],
            help="Upload all source documents the agent should use.",
        )

        csv_file = st.file_uploader(
            "CSV Data File (optional)",
            type=["csv"],
            help="Optional: a CSV catalogue or data file for lookup tool.",
        )

    interactive_mode = st.checkbox(
        "Enable clarifying questions (interactive)",
        value=False,
        help="If checked, ForgeAI will ask up to 5 clarifying questions before generating.",
    )

    run_btn = st.button(
        "⚡ Run ForgeAI",
        type="primary",
        disabled=not brief or not uploaded_files or (provider == "groq" and not groq_key),
        use_container_width=True,
    )

    if provider == "groq" and not groq_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar to continue.")

    if run_btn and brief and uploaded_files:
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_root = PROJECT_ROOT / "artifacts" / f"ui_{run_stamp}"
        doc_folder = run_root / "docs"
        output_dir = run_root / "output"
        doc_folder.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        for uf in uploaded_files:
            (doc_folder / uf.name).write_bytes(uf.getvalue())

        csv_path = ""
        if csv_file:
            csv_dest = doc_folder / csv_file.name
            csv_dest.write_bytes(csv_file.getvalue())
            csv_path = str(csv_dest)

        with st.spinner("ForgeAI is running... this may take 2-5 minutes."):
            try:
                _sync_settings(
                    groq_key=groq_key,
                    provider=provider,
                    generator_model=generator_model,
                    judge_model=judge_model,
                    max_iterations=max_iterations,
                    token_budget=token_budget,
                )
                from forge.pipeline import run_pipeline

                report = run_pipeline(
                    brief=brief,
                    doc_folder=doc_folder,
                    output_dir=output_dir,
                    interactive=False,
                    csv_path=csv_path,
                    max_iterations=max_iterations,
                )

                agent_def_json = (output_dir / "agent_definition_final.json").read_text(encoding="utf-8")
                report_md_path = output_dir / "final_report.md"

                st.session_state["last_report"] = report
                st.session_state["last_agent_def_json"] = agent_def_json
                st.session_state["last_report_md"] = (
                    report_md_path.read_text(encoding="utf-8") if report_md_path.exists() else ""
                )
                # Auto-load forged agent (and its persistent docs) into Chat tab
                st.session_state["chat_agent_json"] = agent_def_json
                st.session_state.pop("chat_runner", None)
                st.session_state.pop("chat_source_sig", None)

                st.success(f"✅ Pipeline complete! Final Score: {report.final_score:.1%}")

            except ValueError as exc:
                st.error(f"Pipeline aborted: {exc}")
            except Exception as exc:
                st.error(f"Pipeline failed: {exc}")
                import traceback
                st.code(traceback.format_exc())

    # Display results
    if "last_report" in st.session_state:
        report = st.session_state["last_report"]
        st.divider()
        st.header(f"📊 Results: {report.agent_definition.name}")

        col_a, col_b, col_c, col_d = st.columns(4)
        col_a.metric("Final Score", f"{report.final_score:.1%}")
        col_b.metric("Iterations", report.total_iterations)
        col_c.metric("Cases Passed", f"{len(report.still_passing)}")
        col_d.metric("Cases Failed", f"{len(report.still_failing)}")

        st.subheader("📋 Scorecards")
        scorecard_data = [
            {
                "Iteration": sc.iteration,
                "Score": f"{sc.overall_score:.1%}",
                "Passed": sc.passed,
                "Failed": sc.failed,
            }
            for sc in report.scorecards
        ]
        st.table(scorecard_data)

        st.subheader("🔍 Honest Assessment")
        st.markdown(report.honest_assessment)

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("❌ Still Failing")
            for f in report.still_failing[:10]:
                st.markdown(f"- {f}")

        with col_right:
            st.subheader("✅ Still Passing")
            for p in report.still_passing[:10]:
                st.markdown(f"- {p}")

        st.subheader("🤖 System Prompt")
        st.code(report.agent_definition.system_prompt, language="text")

        st.subheader("📥 Download Artifacts")
        agent_json = json.dumps(
            report.agent_definition.model_dump(mode="json"), indent=2
        )
        st.download_button(
            "Download Agent Definition",
            agent_json,
            file_name="agent_definition.json",
            mime="application/json",
        )

        report_md = st.session_state.get("last_report_md", "")
        st.download_button(
            "Download Final Report (Markdown)",
            report_md or report.honest_assessment,
            file_name="final_report.md",
            mime="text/markdown",
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: CHAT
# ══════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("💬 Chat with Agent")
    st.markdown(
        "Chat with your freshly forged agent, load a saved run/demo agent, "
        "or upload an `agent_definition.json`."
    )

    if provider == "groq" and not groq_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar (or set `GROQ_API_KEY` in `.env`) to chat.")

    # Agent selection controls
    ctrl_col1, ctrl_col2 = st.columns(2)

    with ctrl_col1:
        if "last_agent_def_json" in st.session_state:
            if st.button("✨ Use Last Forged Agent", use_container_width=True):
                st.session_state["chat_agent_json"] = st.session_state["last_agent_def_json"]
                st.session_state.pop("chat_runner", None)
                st.session_state.pop("chat_source_sig", None)
                st.session_state.pop("chat_extra_doc_paths", None)

        saved_agents = _discover_saved_agents()
        if saved_agents:
            selected_saved = st.selectbox(
                "Load Saved / Demo Agent",
                list(saved_agents.keys()),
                key="chat_saved_select",
            )
            if st.button("📂 Load Selected Agent", use_container_width=True):
                st.session_state["chat_agent_json"] = saved_agents[selected_saved].read_text(encoding="utf-8")
                st.session_state.pop("chat_runner", None)
                st.session_state.pop("chat_source_sig", None)
                st.session_state.pop("chat_extra_doc_paths", None)

    with ctrl_col2:
        def_file = st.file_uploader(
            "Or upload an agent_definition.json",
            type=["json"],
            key="chat_def_upload",
        )
        if def_file is not None:
            uploaded_json = def_file.getvalue().decode("utf-8")
            if uploaded_json and uploaded_json != st.session_state.get("chat_uploaded_json_raw"):
                st.session_state["chat_uploaded_json_raw"] = uploaded_json
                st.session_state["chat_agent_json"] = uploaded_json
                st.session_state.pop("chat_runner", None)
                st.session_state.pop("chat_source_sig", None)

        chat_doc_files = st.file_uploader(
            "Optional: upload source docs for retrieval",
            accept_multiple_files=True,
            type=["pdf", "txt", "csv", "md"],
            key="chat_docs_upload",
            help="Needed only if the uploaded JSON points to missing document paths.",
        )

    extra_doc_paths: list[str] = []
    extra_doc_sig = ""
    if chat_doc_files:
        doc_hash = hashlib.md5(
            b"".join(uf.name.encode() + uf.getvalue() for uf in chat_doc_files)
        ).hexdigest()[:10]
        chat_docs_dir = PROJECT_ROOT / "artifacts" / f"ui_chat_docs_{doc_hash}"
        chat_docs_dir.mkdir(parents=True, exist_ok=True)
        for uf in chat_doc_files:
            dest = chat_docs_dir / uf.name
            if not dest.exists():
                dest.write_bytes(uf.getvalue())
            extra_doc_paths.append(str(dest))
        extra_doc_sig = doc_hash

    # Initialize or reload runner whenever agent JSON or uploaded docs change
    chat_json = st.session_state.get("chat_agent_json", "")
    if chat_json:
        source_sig = hashlib.md5(f"{chat_json}|{extra_doc_sig}".encode("utf-8")).hexdigest()
        if st.session_state.get("chat_source_sig") != source_sig or "chat_runner" not in st.session_state:
            try:
                from forge.models import AgentDefinition
                from forge.runner.agent_runner import AgentRunner

                _sync_settings(
                    groq_key=groq_key,
                    provider=provider,
                    generator_model=generator_model,
                    judge_model=judge_model,
                    max_iterations=max_iterations,
                    token_budget=token_budget,
                )
                agent_def = AgentDefinition.model_validate_json(chat_json)
                if extra_doc_paths:
                    agent_def.document_paths = extra_doc_paths

                runner = AgentRunner(agent_def, run_id=f"uichat_{source_sig[:10]}")
                with st.spinner(f"Indexing knowledge base for {agent_def.name}..."):
                    runner.initialize()

                st.session_state["chat_runner"] = runner
                st.session_state["chat_source_sig"] = source_sig
                st.session_state["chat_history"] = []
            except Exception as exc:
                st.error(f"Failed to load agent: {exc}")

    # Active chat panel
    if "chat_runner" in st.session_state:
        runner = st.session_state["chat_runner"]

        status_col, reset_col = st.columns([4, 1])
        with status_col:
            chunk_count = getattr(
                runner,
                "_indexed_chunks_count",
                len(runner._retriever._chunks) if getattr(runner, "_retriever", None) else 0,
            )
            kb_status = (
                f"✅ {chunk_count} chunks indexed"
                if getattr(runner, "_retriever", None) is not None
                else "⚠️ No documents found (upload source docs above for grounded answers)"
            )
            tools_str = ", ".join(runner._def.selected_tools) or "none"
            st.info(f"**Agent:** `{runner._def.name}` | **KB:** {kb_status} | **Tools:** {tools_str}")

        with reset_col:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state["chat_history"] = []
                runner.reset_conversation()
                st.rerun()

        for msg in st.session_state.get("chat_history", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_msg = st.chat_input(
            "Ask the agent a question...",
            key="chat_user_msg",
            disabled=(provider == "groq" and not groq_key),
        )
        if user_msg:
            st.session_state["chat_history"].append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        _sync_settings(
                            groq_key=groq_key,
                            provider=provider,
                            generator_model=generator_model,
                            judge_model=judge_model,
                            max_iterations=max_iterations,
                            token_budget=token_budget,
                        )
                        response = runner.chat(user_msg)
                    except Exception as exc:
                        response = f"Error: {exc}"
                st.markdown(response)
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": response}
                )
    else:
        st.caption("Forge an agent in Tab 1, pick a saved/demo agent, or upload an `agent_definition.json` above to start chatting.")

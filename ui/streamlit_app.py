"""
ui/streamlit_app.py
--------------------
Streamlit web UI for ForgeAI.
Provides two tabs:
  🔨 Forge  — Run the pipeline on a brief + documents
  💬 Chat   — Chat with any generated agent definition
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

# Ensure project root is in sys.path regardless of launch directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="ForgeAI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key

    provider = st.selectbox("LLM Provider", ["groq", "openai"], index=0)
    os.environ["FORGE_LLM_PROVIDER"] = provider

    generator_model = st.selectbox(
        "Generator Model",
        ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
        help="Model used to generate requirements, agent definitions, and eval sets",
    )
    os.environ["FORGE_GENERATOR_MODEL"] = generator_model

    judge_model = st.selectbox(
        "Judge Model",
        ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        index=0,
        help="Model used to evaluate agent responses (kept separate from generator)",
    )
    os.environ["FORGE_JUDGE_MODEL"] = judge_model

    max_iterations = st.slider("Max Optimizer Iterations", 1, 5, 3)
    os.environ["FORGE_MAX_ITERATIONS"] = str(max_iterations)

    token_budget = st.slider(
        "Token Budget (0 = unlimited)",
        min_value=0,
        max_value=1_500_000,
        value=600_000,
        step=100_000,
        help="Stops optimization gracefully once reached. 0 disables the cap.",
    )
    os.environ["FORGE_TOKEN_BUDGET"] = str(token_budget)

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
        disabled=not brief or not uploaded_files or not groq_key,
        use_container_width=True,
    )

    if not groq_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar to continue.")

    if run_btn and brief and uploaded_files:
        # Save uploaded files to temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            doc_folder = Path(tmpdir) / "docs"
            doc_folder.mkdir()

            for uf in uploaded_files:
                (doc_folder / uf.name).write_bytes(uf.getvalue())

            csv_path = ""
            if csv_file:
                csv_dest = doc_folder / csv_file.name
                csv_dest.write_bytes(csv_file.getvalue())
                csv_path = str(csv_dest)

            # Run pipeline
            with st.spinner("ForgeAI is running... this may take 2-5 minutes."):
                try:
                    from dotenv import load_dotenv
                    load_dotenv()

                    # Re-apply sidebar choices after load_dotenv so UI overrides win
                    os.environ["FORGE_LLM_PROVIDER"] = provider
                    os.environ["FORGE_GENERATOR_MODEL"] = generator_model
                    os.environ["FORGE_JUDGE_MODEL"] = judge_model
                    os.environ["FORGE_MAX_ITERATIONS"] = str(max_iterations)
                    os.environ["FORGE_TOKEN_BUDGET"] = str(token_budget)
                    if groq_key:
                        os.environ["GROQ_API_KEY"] = groq_key

                    from forge.config import settings
                    settings.refresh_from_env()

                    from forge.pipeline import run_pipeline

                    output_dir = Path(tmpdir) / "output"

                    report = run_pipeline(
                        brief=brief,
                        doc_folder=doc_folder,
                        output_dir=output_dir,
                        interactive=False,  # UI is non-interactive
                        csv_path=csv_path,
                        max_iterations=max_iterations,
                    )

                    # Store results in session state
                    st.session_state["last_report"] = report
                    st.session_state["last_agent_def_json"] = (
                        output_dir / "agent_definition_final.json"
                    ).read_text()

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
        "Load any `agent_definition.json` produced by ForgeAI and chat with the agent."
    )

    # Option 1: Use the most recently forged agent
    if "last_agent_def_json" in st.session_state:
        st.info("✨ A freshly forged agent is ready to chat!")
        use_last = st.button("Use Last Forged Agent")
        if use_last:
            st.session_state["chat_agent_json"] = st.session_state["last_agent_def_json"]

    # Option 2: Upload a definition file
    def_file = st.file_uploader(
        "Or upload an agent_definition.json",
        type=["json"],
        key="chat_def_upload",
    )
    if def_file:
        st.session_state["chat_agent_json"] = def_file.read().decode()

    # Initialize chat session
    if "chat_agent_json" in st.session_state and "chat_runner" not in st.session_state:
        try:
            from forge.models import AgentDefinition
            from forge.runner.agent_runner import AgentRunner

            agent_def = AgentDefinition.model_validate_json(
                st.session_state["chat_agent_json"]
            )
            runner = AgentRunner(agent_def, run_id="ui-chat")
            # Note: without doc paths, retrieval won't work — expected for demo
            runner._retriever = None
            st.session_state["chat_runner"] = runner
            st.session_state["chat_history"] = []
            st.success(f"Agent loaded: {agent_def.name}")
        except Exception as exc:
            st.error(f"Failed to load agent: {exc}")

    if "chat_runner" in st.session_state:
        runner = st.session_state["chat_runner"]
        st.info(f"**Agent:** {runner._def.name} | **Tools:** {', '.join(runner._def.selected_tools)}")

        # Display chat history
        for msg in st.session_state.get("chat_history", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Chat input
        user_msg = st.chat_input("Ask the agent a question...")
        if user_msg:
            st.session_state["chat_history"].append({"role": "user", "content": user_msg})
            with st.chat_message("user"):
                st.markdown(user_msg)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        response = runner.chat(user_msg)
                    except Exception as exc:
                        response = f"Error: {exc}"
                st.markdown(response)
                st.session_state["chat_history"].append(
                    {"role": "assistant", "content": response}
                )

        if st.button("🗑️ Clear Chat History"):
            st.session_state["chat_history"] = []
            runner.reset_conversation()
            st.rerun()

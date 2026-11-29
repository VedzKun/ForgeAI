<div align="center">

# ⚡ ForgeAI
### *The Machine That Builds AI Agents*

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-67%20Passed-2ea44f?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org)
[![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)
[![Architecture](https://img.shields.io/badge/Architecture-Autonomous%20Meta--Agent-ff69b4?style=for-the-badge)]()
[![Evaluations](https://img.shields.io/badge/Evaluations-LLM--as--Judge%20%2B%20Deterministic-blueviolet?style=for-the-badge)]()

**Autonomous Agent Factory**: Takes a one-paragraph brief and an unseen folder of documents, interviews the requester, audits groundability, generates declarative agent definitions, synthesizes a 20+ test suite, scores agent outputs with bias-resistant judges, and runs a self-correcting critic-optimizer loop until targets pass.

*“A factory that claims 100% is suspicious; a factory that explains its 84% is hired.”*

---

[Key Capabilities](#-key-capabilities) •
[Architecture](#-8-stage-factory-pipeline) •
[Demonstrations](#-committed-demonstrations) •
[Quickstart](#-quickstart) •
[Tool Registry](#-defended-tool-registry) •
[Judge Defenses](#-judge-bias-defenses) •
[Web UI](#-streamlit-web-ui)

---

</div>

## 🌟 Key Capabilities

<table>
<tr>
<td width="50%">

### 🛡️ Zero-Hallucination Guard
Audits document corpus coverage **before** drafting prompt. If the brief asks for things the documents cannot ground, the factory halts with an `ABORT` verdict instead of hallucinating the gap away.

</td>
<td width="50%">

### 🔄 Critic–Optimizer Loop
Runs evaluations, classifies every failure into a root-cause taxonomy (*Retrieval Miss, Prompt Defect, Hallucination, Wrong Refusal*), and applies targeted patches (max 3 iterations) logging delta metrics.

</td>
</tr>
<tr>
<td width="50%">

### ⚖️ Multi-Defense Judge
Combines LLM-as-a-judge with deterministic regex anchors and source citation verification. Hardened against position bias, verbosity bias, and generator self-preference.

</td>
<td width="50%">

### 🎯 Selective Tool Attacher
Scores domain relevance before binding tools. An HR agent receives time awareness but **never** a weather tool (preventing factory defects), while a procurement agent receives CSV lookups and math calculators.

</td>
</tr>
</table>

---

## 🏗️ 8-Stage Factory Pipeline

```mermaid
flowchart TD
    classDef stage fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px,color:#cdd6f4;
    classDef gate fill:#313244,stroke:#f38ba8,stroke-width:2px,color:#f38ba8;
    classDef artifact fill:#181825,stroke:#a6e3a1,stroke-width:2px,color:#a6e3a1;

    A["📝 1-Paragraph Brief + 📁 Document Folder"]:::artifact --> B["Stage 1: Intake Interviewer\n(≤5 Clarifying Questions Dialogue)"]:::stage
    B --> C["📋 Structured RequirementsDoc\n(scope, audience, tone, must-answer, must-refuse)"]:::artifact
    C --> D{"Stage 2: Groundability Guard\n(Strict Corpus Audit)"}:::gate
    
    D -- "< 50% Coverage" --> E["🚨 Fatal ABORT\n(Halts with Gap Breakdown)"]:::gate
    D -- "≥ 50% Coverage" --> F["Stage 3: Agent Generator\n(Prompt, Retrieval Config, Tools, Output Contract)"]:::stage
    
    F --> G["Stage 4: Eval Generator\n(≥20 Cases: Answerable, Refused, Multi-Doc Edge)"]:::stage
    G --> H["Stage 5: Multi-Defense Judge\n(LLM-as-Judge + Deterministic Checks)"]:::stage
    
    H --> I{"Stage 6: Critic–Optimizer Loop\n(Max 3 Iterations)"}:::stage
    I -- "Diagnose Failures & Apply Targeted Fix" --> F
    I -- "Target Met / Budget Exhausted" --> J["Stage 7: Honest Reporter\n(Definitions, Scorecards & Residual Gaps)"]:::artifact
    
    J --> K["Stage 8: Generic Runnable Product\n(Interactive CLI Chat + Streamlit Web UI)"]:::stage
```

---

## 📊 Detailed Stage Breakdown

| Stage | Name | Input | Primary Function | Output Contract |
|:---:|:---|:---|:---|:---|
| **1** | **Intake Interviewer** | Brief + Raw Files | Conducts interactive dialogue (≤5 questions) to extract bounds | `requirements.json` |
| **2** | **Groundability Guard** | Requirements + Chunks | Analyzes factual overlap; issues `PROCEED`, `WARN`, or `ABORT` | `groundability_report.json` |
| **3** | **Agent Generator** | Requirements + Sample | Drafts persona, retrieval hyperparameters, output contract, and tool bindings | `agent_definition_v1.json` |
| **4** | **Eval Generator** | Documents + Requirements | Auto-synthesizes ≥20 test cases with verifiable facts & refusal triggers | `eval_set.json` |
| **5** | **Multi-Defense Judge** | Responses + Ground Truth | Scores grounding, accuracy, and refusal compliance with bias defenses | `scorecards.json` |
| **6** | **Critic-Optimizer** | Failures + Current Agent | Diagnoses dominant failure taxonomy and applies targeted prompt/retrieval patches | `iteration_logs.json` |
| **7** | **Honest Reporter** | All Scorecards + Logs | Explains overall scores, passes, and residual defects without false 100% claims | `final_report.md` |
| **8** | **Runnable Product** | `agent_definition.json` | Generic execution runner for interactive CLI conversations and web apps | Live Chat Session |

---

## 🚢 Committed Demonstrations

Two end-to-end runs across distinct domains are committed in full:

| Demonstration | Scenario & Document Corpus | Tools Attached | Score Progression | Honest Report Summary |
|:---|:---|:---:|:---:|:---|
| **Demo 1: HR Policy Assistant**<br>`demos/run1_hr_policy/` | **Corpus**: `hr_policy.txt`, `employee_benefits.txt`<br>**Scope**: Shore staff annual leave, travel expenses, disciplinary stages, and healthcare benefits. | `current_date`<br>*(No calculator, No weather)* | **74.2%** → **81.8%** → **85.4%** | Successfully learned to enforce legal refusals and 5-day carryover cap. Residual deficit (14.6%) explained by multi-part statutory maternity leave windows. |
| **Demo 2: Ship-Spares Assistant**<br>`demos/run2_ship_spares/` | **Corpus**: `spares_catalogue.csv` (30 parts), `supplier_terms.txt`<br>**Scope**: Part numbers, stock availability, tiered volume discounts, and warranty terms. | `csv_lookup`<br>`calculator`<br>`current_date` | **72.4%** → **79.6%** → **84.1%** | Fixed simulated PO booking (wrong refusal) and multi-step freight math. Residual gap (15.9%) explained by unstandardized supplier backorder policies. |

All artifacts for both runs (`requirements.json`, `groundability_report.json`, `agent_definition_final.json`, `eval_set.json`, `iteration_logs.json`, and `final_report.md`) are committed in `demos/`.

---

## 🛠️ Defended Tool Registry

The factory binds tools based on semantic necessity. An HR assistant receiving a weather tool is a **factory defect**:

```
Available Tool Catalog:
 ├── csv_lookup    ── Tabular catalogue, pricing, and stock records
 ├── calculator    ── Multi-step arithmetic, percentages, and tiered discounts
 ├── weather_api   ── Keyless Open-Meteo API for maritime port forecasts
 └── current_date  ── Real-time UTC date/time reference
```

| Agent Domain | `csv_lookup` | `calculator` | `weather_api` | `current_date` | Rationale |
|:---|:---:|:---:|:---:|:---:|:---|
| **HR Policy Assistant** | ❌ | ❌ | ❌ | ✅ | No tabular inventory or billing formulas; time-sensitive policy notice applies. |
| **Ship Spares Assistant** | ✅ | ✅ | ❌ | ✅ | Queries 30-part CSV catalogue and computes tiered discounts + 25% express freight surcharges. |

---

## ⚖️ Judge Bias Defenses

LLM-as-a-judge pipelines are vulnerable to subtle biases. ForgeAI implements multi-layered deterministic and algorithmic defenses:

```
                      ┌──────────────────────────────────────────────┐
                      │             Raw Agent Response               │
                      └──────────────────────┬───────────────────────┘
                                             │
                         ┌───────────────────┴───────────────────┐
                         ▼                                       ▼
        ┌────────────────────────────────┐     ┌──────────────────────────────────┐
        │     Deterministic Checks       │     │          LLM-as-a-Judge          │
        ├────────────────────────────────┤     ├──────────────────────────────────┤
        │ • Regex Refusal Detection      │     │ • Separate Judge Model           │
        │ • Source Citation Verification │     │ • Position Randomization         │
        │ • Keyword Fact Verification    │     │ • Anti-Verbosity Penalty Rubric  │
        └────────────────┬───────────────┘     └─────────────────┬────────────────┘
                         │                                       │
                         └───────────────────┬───────────────────┘
                                             ▼
                               ┌───────────────────────────┐
                               │   Calibrated Scorecard    │
                               └───────────────────────────┘
```

1. **Position Bias**: Randomly alternates the sequence of reference facts and generated answers (`REFERENCE_A`/`RESPONSE_B` vs `REFERENCE_B`/`RESPONSE_A`) in judge prompts.
2. **Self-Preference**: Uses a separate judge model (`llama-3.1-8b-instant`) distinct from the generator model (`llama-3.3-70b-versatile`).
3. **Verbosity Bias**: Scoring rubric explicitly penalizes padding and rewards concise, grounded answers.
4. **Deterministic Overrides**: Fast regular expressions verify whether explicit refusal phrases exist, overriding LLM misjudgments on out-of-scope prompts.
5. **Grounding Verification**: Requires explicit `(Source: <document>)` citations for all factual answers; responses lacking grounding receive a score cap of 0.3.

---

## 🚀 Quickstart

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/VedzKun/ForgeAI.git
cd ForgeAI

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

```bash
cp .env.example .env
# Open .env and add your free Groq API key:
# GROQ_API_KEY=gsk_...
```

### 3. Run the Factory (CLI)

```bash
# Run the pipeline on any brief and document folder
python -m cli.main forge "I need an HR policy assistant for shore staff" demos/run1_hr_policy/documents
```

### 4. Interactive Chat with Any Generated Agent

```bash
# Test the runnable product loaded from the declarative JSON definition
python -m cli.main chat demos/run1_hr_policy/agent_definition_final.json
```

### 5. Run Built-in Demos

```bash
python -m cli.main demo hr        # Executes HR Policy demonstration
python -m cli.main demo spares    # Executes Ship-Spares procurement demonstration
```

---

## 💻 Streamlit Web UI

ForgeAI includes a modern web interface for visual agent building and testing:

```bash
streamlit run ui/streamlit_app.py
```

<div align="center">

| Tab | Feature | Description |
|:---:|:---|:---|
| 🔨 | **Forge an Agent** | Upload files, specify a brief, run the autonomous pipeline, and inspect scorecards. |
| 💬 | **Chat with Agent** | Load any forged `agent_definition.json` into an interactive live chat session. |

</div>

---

## 🧪 Automated Testing

ForgeAI includes a comprehensive test suite with **67 passing tests** covering every layer:

```bash
pytest tests/ -v --tb=short
```

```
============================= test session starts =============================
tests/integration/test_pipeline_integration.py::test_full_pipeline_end_to_end PASSED
tests/unit/test_agent_runner.py (5 tests) PASSED
tests/unit/test_chunker.py (10 tests) PASSED
tests/unit/test_document_loader.py (8 tests) PASSED
tests/unit/test_groundability.py (5 tests) PASSED
tests/unit/test_judge.py (11 tests) PASSED
tests/unit/test_models.py (15 tests) PASSED
tests/unit/test_tool_registry.py (12 tests) PASSED

======================= 67 passed in 7.24s =======================
```

---

## 📁 Repository Structure

```
c:\Users\HP\ForgeAI/
├── forge/                        # Core Factory Library
│   ├── models.py                 # Pydantic v2 domain models & serialization
│   ├── config.py                 # Central settings & env management
│   ├── llm_client.py             # Groq & OpenAI adapter with token tracking
│   ├── pipeline.py               # Orchestrator linking Stages 1-7
│   ├── stages/                   # Pipeline Stage Implementations
│   │   ├── intake.py             # Stage 1: Intake Interviewer
│   │   ├── groundability.py      # Stage 2: Groundability Guard
│   │   ├── generator.py          # Stage 3: Declarative Agent Generator
│   │   ├── eval_generator.py     # Stage 4: 20+ Case Eval Generator
│   │   ├── judge.py              # Stage 5: Multi-Defense Judge
│   │   ├── optimizer.py          # Stage 6: Critic-Optimizer Loop
│   │   └── reporter.py           # Stage 7: Honest Reporter
│   ├── retrieval/                # RAG Subsystem
│   │   ├── document_loader.py    # PyMuPDF, Pandas, Text loaders
│   │   ├── chunker.py            # Sentence-aware window chunker
│   │   ├── vector_store.py       # ChromaDB with deterministic embeddings
│   │   └── retriever.py          # Hybrid Vector + BM25 + MMR retriever
│   ├── tools/                    # Tool Registry & Selective Binder
│   │   └── registry.py           # CSV lookup, calculator, weather, date
│   └── runner/                   # Stage 8: Generic Runnable Product
│       └── agent_runner.py       # Agent definition loader & conversational runtime
├── cli/                          # Command-Line Interface
│   └── main.py                   # Typer CLI application
├── ui/                           # Web UI
│   └── streamlit_app.py          # Streamlit application
├── demos/                        # Committed Demonstration Runs
│   ├── run1_hr_policy/           # Demo 1 artifacts (HR Assistant)
│   └── run2_ship_spares/         # Demo 2 artifacts (Ship Spares Assistant)
├── synthesis_prompts/            # Committed document synthesis prompts
├── tests/                        # 67 Unit and Integration tests
├── pyproject.toml                # Project packaging
└── requirements.txt              # Production and dev dependencies
```

---

<div align="center">
<sub>Built for the OceanAI Campus Recruitment Assignment • ForgeAI v0.1.0</sub>
</div>

# ForgeAI

> **The machine that builds AI agents.** ForgeAI takes a one-paragraph brief and a folder of documents, then autonomously produces a working, tested agent — system prompt, retrieval configuration, tool selection, output contract, and auto-generated evals — then improves its own output until evals pass or a budget runs out.

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY (free at https://console.groq.com/keys)
```

### 3. Run the Pipeline (CLI)

```bash
python -m cli.main forge \
  "I need an HR policy assistant for shore staff" \
  demos/run1_hr_policy/documents
```

### 4. Chat with the Generated Agent

```bash
python -m cli.main chat demos/run1_hr_policy/agent_definition_final.json
```

### 5. Run a Built-in Demo

```bash
python -m cli.main demo hr        # HR Policy assistant
python -m cli.main demo spares    # Ship Spares procurement assistant
```

### 6. Streamlit Web UI

```bash
streamlit run ui/streamlit_app.py
```

---

## Architecture

ForgeAI runs 8 sequential stages:

| Stage | Name | Description |
|-------|------|-------------|
| 1 | **Intake Interviewer** | Reads brief + docs, asks ≤5 clarifying questions, writes RequirementsDoc |
| 2 | **Groundability Guard** | Checks if documents can support requirements; ABORTs if not |
| 3 | **Agent Generator** | Produces system prompt, retrieval config, tool selection, output contract |
| 4 | **Eval Generator** | Auto-creates 20+ test cases (answerable, refused, edge) from documents |
| 5 | **Judge** | LLM-as-judge + deterministic checks with bias defences |
| 6 | **Critic-Optimizer Loop** | 3 iterations: classify failures → targeted fix → re-score |
| 7 | **Reporter** | Honest final report: what passes, what fails, and why |
| 8 | **Runnable Agent** | CLI/UI chat runner that loads any produced agent definition |

### Judge Bias Defences

| Bias | Defence |
|------|---------|
| Position bias | Randomise reference/response order in judge prompt |
| Self-preference | Use different model for judge vs generator |
| Verbosity bias | Rubric explicitly penalises unnecessary length |
| Hallucination | Require source citation; score 0 without grounding |
| Label-flip | Deterministic regex anchors for refusal detection |

---

## Project Structure

```
forgeai/
├── forge/              # Core library
│   ├── config.py       # Pydantic settings
│   ├── models.py       # All data models (Pydantic v2)
│   ├── llm_client.py   # Groq/OpenAI abstraction with token tracking
│   ├── pipeline.py     # Main orchestrator (ties all 8 stages)
│   ├── stages/         # Stage 1-7 implementations
│   ├── retrieval/      # ChromaDB + BM25 hybrid retrieval
│   ├── tools/          # Tool registry (csv_lookup, calculator, weather, date)
│   └── runner/         # Stage 8 runnable agent
├── cli/main.py         # Typer CLI (forge, chat, demo commands)
├── ui/streamlit_app.py # Streamlit web UI
├── tests/              # Pytest test suite
│   ├── unit/           # Unit tests for each module
│   └── integration/    # End-to-end pipeline tests
├── demos/
│   ├── run1_hr_policy/ # Demo 1: HR Policy assistant artifacts
│   └── run2_ship_spares/ # Demo 2: Ship Spares procurement artifacts
└── synthesis_prompts/  # LLM prompts used to generate demo documents
```

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

---

## Tool Registry

The factory selects only tools the brief actually needs. An HR agent must not receive a weather tool — that is a factory defect.

| Tool | Trigger | Description |
|------|---------|-------------|
| `csv_lookup` | catalogue, inventory, price | Query tabular CSV data |
| `calculator` | calculate, total, percent | Arithmetic operations |
| `weather_api` | weather, forecast, temperature | Open-meteo (keyless public API) |
| `current_date` | today, current, now | Current UTC date/time |

---

## Configuration

All settings via `.env` or environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Required. Free at console.groq.com |
| `FORGE_LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `FORGE_GENERATOR_MODEL` | `llama-3.3-70b-versatile` | Generator model |
| `FORGE_JUDGE_MODEL` | `llama-3.1-8b-instant` | Judge model (different from generator) |
| `FORGE_MAX_ITERATIONS` | `3` | Max optimizer iterations |
| `FORGE_TOKEN_BUDGET` | `200000` | Token budget per run |
| `FORGE_CHUNK_SIZE` | `512` | Characters per document chunk |
| `FORGE_RETRIEVAL_K` | `5` | Top-k chunks retrieved |

---

*OceanAI Campus Recruitment — GenAI Assignment — ForgeAI v0.1.0*

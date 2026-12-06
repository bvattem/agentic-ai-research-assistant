# Agentic AI Research Assistant

**Python · OpenAI API · Hugging Face · LangChain · LangGraph**

A Python agent system that breaks complex research questions into steps, calls tools (web search), and returns a final answer with a structured reasoning trace.

It uses a **Planner → Executor → Evaluator** multi-agent architecture. One agent plans the tasks, others handle retrieval and reasoning, and an evaluator checks each result before the system moves on. This makes responses more reliable and cuts down on hallucinated output.

- **LLMs:** GPT (OpenAI API) and LLaMA (Hugging Face Transformers), selected with one setting in `.env` (OpenAI by default). Local Ollama models are supported too (see [LLM provider](#llm-provider)).
- **Orchestration:** LangChain, LangGraph
- **Tools:** Tavily web search
- **Structured output and validation:** Pydantic

The main project is **`04-multi-agent-research-system`**. Folders `01`–`03` are the supporting projects that led up to it.

---

## Architecture: 04-multi-agent-research-system

```
User question
   │
   ▼
[Planner]    breaks the question into 3–7 single-question research tasks
   │
   ▼
[Search]     Tavily web search for the current task          ◄──────────┐
   │                                                                     │
   ▼                                                                     │
[Analyzer]   summary + key points from the sources                       │
   │                                                                     │
   ▼                                                                     │
[Evaluator]  is the evidence sufficient? (yes / no + reasoning)          │
   │                                                                     │
   ├── no  → [Retry] search again (up to MAX_RETRIES) ───────────────────┤
   │                                                                     │
   └── yes → [Advance] next task ── more tasks? ─────────────────────────┘
                                         │ no
                                         ▼
                                    [Reporter]  structured final report
```

The flow is built as a LangGraph `StateGraph` (`graph.py`). Each step reads and writes a shared `ResearchState` (`state.py`), and dependencies are wired in `container.py`.

**Structured output at every step** (Pydantic models in `schemas.py`):

| Model | Produced by | Contents |
| --- | --- | --- |
| `ResearchPlan` | Planner | topic, list of tasks |
| `ResearchFinding` | Analyzer | task, summary, key points, sources, sufficiency flag |
| `ResearchDecision` | Evaluator | `sufficient` (bool), `reasoning` |
| `ResearchReport` | Reporter | title, summary, key findings, conclusion |

---

## Projects in this repo

| Project | What it is | Role |
| --- | --- | --- |
| [`01-tool-calling-agent`](01-tool-calling-agent) | Conversational agent with tool calling and persistent memory, built with a layered architecture (agent, tool registry, repository, memory) | Supporting |
| [`02-rag-document-qa`](02-rag-document-qa) | Question answering over PDF documents with RAG and ChromaDB, served through a FastAPI endpoint | Supporting |
| [`03-research-pipeline`](03-research-pipeline) | Linear research pipeline: Planner → Researcher → Analyzer → Reporter | Supporting |
| [`04-multi-agent-research-system`](04-multi-agent-research-system) | **Main project.** Agentic research with Planner–Executor–Evaluator, retries and conditional routing in LangGraph | **Main** |

Each folder is an independent project with its own `requirements.txt` and `.env`. All four use the same LLM provider settings.

---

## Tech stack

- **Language:** Python 3.10+
- **LLMs:** OpenAI GPT (`langchain-openai`), LLaMA via Hugging Face Transformers (`langchain-huggingface`), Ollama for local runs
- **Agent orchestration:** LangGraph (state graph, conditional edges), LangChain (prompts, chains)
- **Tools / retrieval:** Tavily search (`langchain-tavily`), ChromaDB vector store (project 02)
- **Validation:** Pydantic
- **Config:** python-dotenv

---

## Setup

```bash
git clone https://github.com/bvattem/agentic-ai-research-assistant.git
cd agentic-ai-research-assistant

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r 04-multi-agent-research-system/requirements.txt
```

Create a `.env` file inside `04-multi-agent-research-system/` (it is git-ignored):

```
TAVILY_API_KEY=your_key        # required: web search
LLM_PROVIDER=openai            # openai | huggingface | ollama (default: openai)
OPENAI_API_KEY=your_key        # needed for openai
HF_TOKEN=your_token            # needed for huggingface (gated LLaMA models)
# LLM_MODEL=gpt-4o             # optional: override the default model
```

### LLM provider

Every project gets its model from `get_llm()` in its own `config.py`. In project 04, the planner, analyzer, evaluator and reporter all share that model, so the whole system switches provider with one setting:

| `LLM_PROVIDER` | Backend | Default model |
| --- | --- | --- |
| `openai` (default) | GPT via the OpenAI API (`langchain-openai`) | `gpt-4o-mini` |
| `huggingface` | LLaMA via Hugging Face Transformers (`langchain-huggingface`) | `meta-llama/Llama-3.1-8B-Instruct` |
| `ollama` | Local model via Ollama (`langchain-ollama`) | `qwen3.5:4b` (projects 03, 04), `qwen3:4b` (01, 02) |

Set `LLM_MODEL` to use a different model from the same provider. The model is created once and shared by all agents. An unknown provider or a missing `OPENAI_API_KEY` stops the program with a clear error.

**Provider setup:**
- **OpenAI** *(default)*: add `OPENAI_API_KEY`, and you can leave `LLM_PROVIDER` unset. This is the quickest way to run it, and structured output is most dependable here.
- **Hugging Face / LLaMA**: set `LLM_PROVIDER=huggingface`. The model runs on your own machine, so install `pip install transformers torch accelerate`, request access to the LLaMA model on huggingface.co, and add `HF_TOKEN`. A GPU is recommended.
- **Ollama**: set `LLM_PROVIDER=ollama` to run fully offline with no API key. Install [Ollama](https://ollama.com) and pull the model, for example `ollama pull qwen3.5:4b`.

The final report is generated with `with_structured_output()`. Larger models such as GPT give the most consistent reports, while small local models may need extra retries.

---

## Run the main project

```bash
cd 04-multi-agent-research-system
python main.py
```

Enter your research question when prompted. The assistant prints the planning step, works through each task (search → analyze → evaluate, retrying when evidence is insufficient), and then prints the final report:

```
================================================================================
<Report title>
================================================================================

Summary
...

Key Findings
- ...

Conclusion
...
```

---

## Run the supporting projects

Each project runs from its own folder: install its `requirements.txt` and create a `.env` there with the same provider settings as above.

**01 · Tool-calling agent**

```bash
cd 01-tool-calling-agent
pip install -r requirements.txt
python main.py
```

Chat with the agent. It decides when to call its tools, and it remembers the conversation between runs. Sessions are saved in `memory/`, which is git-ignored.

**02 · RAG document Q&A**

```bash
cd 02-rag-document-qa
pip install -r requirements.txt
```

1. Put one or more PDF files in `02-rag-document-qa/data/`. Any file names work. The folder is created on the first run and is git-ignored, so your documents stay local.
2. Run `python main.py` to chat in the terminal, or `uvicorn api:app --reload` to start the API (`POST /chat` with `{"question": "..."}`).

The first run indexes the PDFs into a local ChromaDB store in `database/`. Later runs reuse it, and the index is rebuilt automatically when you add, remove or change a PDF, or switch embedding model. Answers list the source file and page numbers. Embeddings follow `LLM_PROVIDER` (`text-embedding-3-small` for OpenAI, `all-MiniLM-L6-v2` for Hugging Face, `nomic-embed-text` for Ollama); set `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL` to change them.

**03 · Research pipeline**

```bash
cd 03-research-pipeline
pip install -r requirements.txt
python main.py
```

Needs `TAVILY_API_KEY` in `.env`, like project 04.

---

## Repository structure

```
agentic-ai-research-assistant/
├── 01-tool-calling-agent/           # tool-calling agent with memory
├── 02-rag-document-qa/              # RAG over your PDFs (put them in data/)
├── 03-research-pipeline/            # linear research pipeline
├── 04-multi-agent-research-system/  # main project (LangGraph)
│   ├── main.py          # entry point
│   ├── graph.py         # LangGraph state graph
│   ├── nodes.py         # node functions + routing
│   ├── state.py         # shared ResearchState
│   ├── container.py     # dependency wiring
│   ├── planner.py       # Planner agent
│   ├── search.py        # Tavily search tool
│   ├── analyzer.py      # Analyzer agent
│   ├── evaluator.py     # Evaluator agent
│   ├── reporter.py      # Reporter agent
│   ├── schemas.py       # Pydantic models
│   └── config.py        # get_llm(): OpenAI / LLaMA / Ollama, MAX_RETRIES
└── README.md
```

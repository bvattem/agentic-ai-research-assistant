# Tool-Calling Agent

A production-style conversational AI agent built with Python and LangChain. It runs on GPT (OpenAI API), LLaMA (Hugging Face) or a local Ollama model.

The project focuses on software engineering principles while implementing an AI assistant with memory and tool calling.

---

## Features

- Tool Calling
- Conversation Memory
- Summary Memory
- Persistent JSON Memory
- Session-based Memory
- Repository Pattern
- Dependency Injection
- Tool Registry
- Modular Prompt Management

---

## Technologies

- Python
- LangChain
- OpenAI API, Hugging Face Transformers (LLaMA) or Ollama, selected with `LLM_PROVIDER`
- JSON Storage

---

## Project Structure

```

01-tool-calling-agent/
│
├── memory/
├── prompts/
├── tools/
│
├── agent.py
├── config.py
├── interfaces.py
├── main.py
├── memory.py
├── repository.py
├── tool_registry.py

```

---

## Architecture

```

User
│
▼
Agent
│
├───────────────┐
▼               ▼
Memory      Tool Registry
│               │
▼               ▼
Repository     Tools
│
▼
JSON Storage

```

---

## Current Features

- Multi-turn conversation
- Tool execution
- Session-based memory
- Incremental conversation summary
- Modular architecture

---

## Future Improvements

- RAG Integration
- Vector Database
- Streaming Responses
- FastAPI API
- PostgreSQL Memory
- Redis Cache

---

## Run Locally

### Clone the repository

```bash
git clone https://github.com/bvattem/agentic-ai-research-assistant.git
```

### Navigate to the project

```bash
cd agentic-ai-research-assistant/01-tool-calling-agent
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure the model

Create a `.env` file in this folder:

```
OPENAI_API_KEY=your_key
# LLM_PROVIDER=openai      # openai (default) | huggingface | ollama
# HF_TOKEN=your_token      # for huggingface (LLaMA)
```

To run locally with Ollama instead, set `LLM_PROVIDER=ollama` and pull the model with `ollama pull qwen3:4b`.

### Run

```bash
python main.py
```

---

## Learning Objectives

This project was created to understand:

- AI Agent Architecture
- Memory Systems
- LangChain
- Tool Calling
- Software Design Patterns
- Prompt Engineering
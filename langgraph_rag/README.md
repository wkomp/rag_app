# LangGraph RAG – Local Mistral + Ollama (macOS)

This repository contains a **local Retrieval-Augmented Generation (RAG)** application built with **LangGraph**, **LangChain**, **Chroma**, **HuggingFace embeddings**, and a **locally hosted Mistral model via Ollama**.

The goal of this project is to provide a clean, fully local RAG pipeline that:

* Runs entirely on your machine (no OpenAI / cloud LLM calls)
* Uses modern LangGraph patterns
* Is reproducible with `uv` virtual environments
* Works reliably on **macOS (Apple Silicon or Intel)**

This README documents:

* Required packages
* Installation steps (macOS-specific)
* Common errors encountered and how they were resolved
* How to run the application
* Recommended next steps

---

## 1. Architecture Overview

**High-level flow:**

1. Documents are loaded and embedded using a HuggingFace sentence-transformer
2. Embeddings are stored in a Chroma vector store
3. A LangGraph graph orchestrates retrieval + generation
4. A local **Mistral** model (served by **Ollama**) generates answers
5. A CLI entrypoint streams results to the terminal

```
Documents → Embeddings → Chroma → Retriever → Mistral (Ollama) → Answer
```

---

## 2. Core Dependencies

### Python

* **Python 3.12+** (tested with 3.12.x)
* Managed using **uv** (recommended)
* Note that python3.12 is the most current version supported by pytorch (see https://pytorch.org/get-started/locally/)

### LLM & Embeddings

* **Ollama** (local LLM runtime)
* **Mistral** model (pulled via Ollama)
* **sentence-transformers/all-MiniLM-L6-v2** (HuggingFace embeddings)

### LangChain / LangGraph Stack

* `langchain`
* `langchain-core`
* `langgraph`
* `langchain-ollama`
* `langchain-chroma`

### Vector Store

* `chromadb`

### Supporting Libraries

* `huggingface-hub`
* `pydantic`
* `asyncio`

---

## 3. macOS Installation Guide (Step-by-Step)

### 3.1 Install Ollama

Download and install Ollama:

👉 [https://ollama.com/download](https://ollama.com/download)

Verify installation:

```bash
ollama version
```

Pull the Mistral model:

```bash
ollama pull mistral
ollama list
```

You should see:

```
mistral:latest
```

---

### 3.2 Fix macOS Ollama Binary Path (IMPORTANT)

On macOS, Ollama installs to:

```
/opt/homebrew/bin/ollama
```

However, **LangChain expects the binary at**:

```
/usr/local/bin/ollama
```

This mismatch causes runtime errors like:

```
fork/exec /usr/local/bin/ollama: no such file or directory
```

#### ✅ Solution (required once)

Create a symlink:

```bash
sudo mkdir -p /usr/local/bin
sudo ln -s /opt/homebrew/bin/ollama /usr/local/bin/ollama
```

Verify:

```bash
ls -l /usr/local/bin/ollama
```

---

### 3.3 Set Up Python Environment (uv)

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create and sync the environment:

```bash
uv venv
uv pip install -r requirements.txt
```

> ⚠️ Rebuilding the venv was **not required** during debugging. Most issues were binary-path related, not dependency corruption.

---

## 4. Required Python Packages

A representative `requirements.txt`:

```
langchain>=1.2.7
langchain-core>=1.2.7
langgraph
langchain-ollama
langchain-chroma
chromadb
sentence-transformers
huggingface-hub
pydantic
```

---

## 5. Running the Application

From the project root:

```bash
uv run python -m rag_app.cli --question "Summarize the documents in 2 sentences"
```

Expected behavior:

* Embeddings load once
* Chroma initializes
* Ollama spins up Mistral
* A summarized answer is printed

---

## 6. Common Errors & How They Were Solved

### ❌ `ChatOllama object is not callable`

**Cause:**
Using `llm(prompt)` instead of the correct chat API.

**Fix:**
Use one of:

* `llm.invoke([...])`
* `llm.generate([[messages]])`

---

### ❌ `AttributeError: 'str' object has no attribute 'content'`

**Cause:**
Passing raw strings to chat models.

**Fix:**
Wrap prompts as chat messages:

* `HumanMessage(content="...")`

---

### ❌ `ModuleNotFoundError: langchain.schema`

**Cause:**
LangChain ≥1.0 removed `langchain.schema`.

**Fix:**
Avoid schema imports entirely or use message objects provided directly by the chat model interface.

---

### ❌ `fork/exec /usr/local/bin/ollama: no such file or directory`

**Cause:**
LangChain expects Ollama in `/usr/local/bin`, but macOS installs it to `/opt/homebrew/bin`.

**Fix:**
Create a symlink (see Section 3.2).

This was the **primary blocking issue**.

---

### ⚠️ HuggingFace Warnings (`UNEXPECTED embeddings.position_ids`)

**Cause:**
Normal warning when loading sentence-transformers with slightly different architectures.

**Resolution:**
Safe to ignore.

---

## 7. Project Structure

```
langgraph_rag/
├── src/
│   └── rag_app/
│       ├── cli.py        # CLI entrypoint
│       ├── graph.py      # LangGraph definition
│       └── loaders.py    # Document loading (if present)
├── requirements.txt
├── README.md
└── pyproject.toml
```

---

## 8. Recommended Next Steps

### 🔹 Technical Improvements

* Migrate fully to **LangGraph node abstractions** (separate retrieve / generate nodes)
* Add **token streaming** to the CLI
* Cache embeddings to disk explicitly
* Add evaluation hooks (retrieval precision / recall)

### 🔹 Model & Retrieval Enhancements

* Experiment with:

  * `nomic-embed-text`
  * `bge-large`
* Add hybrid (BM25 + vector) retrieval
* Introduce reranking

### 🔹 Production Readiness

* Add logging & structured tracing
* Parameterize model + embedding configs
* Add Docker support
* Add batch question support

### 🔹 Advanced Directions

* Graph-based RAG (Neo4j / Snowflake)
* Agentic retrieval strategies
* Fine-tuned local models
* Multi-document reasoning chains

---

## 9. Final Notes

This project demonstrates a **fully local, modern RAG stack** running cleanly on macOS once binary-path issues are resolved.

If something fails:

1. Verify `ollama list` works
2. Verify `/usr/local/bin/ollama` exists
3. Confirm `uv run python` is being used consistently

Once those are correct, the system is stable.

Happy hacking 🚀

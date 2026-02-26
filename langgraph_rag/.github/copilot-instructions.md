# Copilot / AI Agent Instructions for langgraph_rag

This file gives focused, actionable guidance to an AI coding agent working in this repository.

Overview
- Purpose: a local Retrieval-Augmented Generation (RAG) demo using LangGraph, Chroma, HuggingFace embeddings, and a local Mistral LLM served by Ollama.
- High-level flow: ingest -> embed -> persist to Chroma -> retrieve -> generate via Ollama. See src/rag_app/graph.py for the graph definition.

Key files
- `src/rag_app/graph.py`: StateGraph nodes (`retrieve`, `generate`) and the use of `ChatOllama` (streaming enabled). Prefer `graph.ainvoke`/`graph.astream` for async streaming and `graph.invoke` for sync.
- `src/rag_app/vectorstore.py`: embedding construction and Chroma persistence. The `collection_name` is `langgraph-rag` — this is required by `load_retriever`.
- `src/rag_app/ingest.py`: web ingestion + splitting into chunked `Document` objects.
- `src/rag_app/cli.py`: CLI entrypoint; supports `--rebuild` which calls `load_and_split()` and `build_vectorstore()` before running the graph.
- `src/rag_app/rag_init_.py`: convenience script that runs ingestion + build (used for creating the persisted collection).
- `src/rag_app/config.py`: `CHROMA_DIR`, `DATA_DIR`, and `OLLAMA_MODEL` environment defaults.

Important patterns & gotchas (do not change without caution)
- Ollama binary path (macOS): the README documents a required symlink from `/opt/homebrew/bin/ollama` -> `/usr/local/bin/ollama`. If Ollama is not found, the app fails at LLM invocation.
- Chat API usage: code uses `llm.invoke([HumanMessage(...)])` and `ChatOllama` — do not call the LLM as a plain callable (e.g., `llm(prompt)`) — it will error. See `generate_node` in `graph.py`.
- Retriever API: `load_retriever()` returns a Chroma retriever via `vectorstore.as_retriever(search_kwargs={"k": k})`. Ensure `collection_name` and `persist_directory` are consistent when creating and loading.
- Embeddings device hint: `get_embeddings()` sets `device: mps` (macOS). If running on other platforms, expect fallback to CPU.
- Streaming vs sync: the project implements both `ainvoke`/`astream` (for CLI streaming) and `invoke` (sync). Match your change to the correct calling style.

Developer workflows (explicit commands)
- Create venv & install: `uv venv` then `uv pip install -r requirements.txt` (project uses `uv` in README).
- Build vectorstore (fresh):
  - Run: `uv run python -m rag_app.rag_init_` or CLI with `--rebuild`: `uv run python -m rag_app.cli --question "..." --rebuild`
- Run CLI: `uv run python -m rag_app.cli --question "Summarize the documents in 2 sentences"`
- Verify Ollama: `ollama list` and ensure `/usr/local/bin/ollama` symlink exists on macOS (see README commands).

Conventions specific to this repo
- Persistence: Chroma files are placed under `data/chroma` (see `CHROMA_DIR`). Do not hardcode other directories.
- Collection name: `langgraph-rag` is used everywhere — keep it unchanged unless migrating the DB.
- Messages: chat prompts are constructed as `HumanMessage(content=...)` — tests and integrations expect this shape.

When editing or extending the graph
- Add nodes using the `StateGraph` pattern in `graph.py` and wire nodes with `add_edge`. Keep nodes small and deterministic.
- Retrieval should only use `load_retriever(k=...)` to get consistent `k` behavior and Chroma settings.
- For streaming CLI changes, use `stream_answer` and `graph.astream(...)` to yield token updates.

What not to modify lightly
- `vectorstore.py`'s `collection_name` and `persist_directory` usage.
- `graph.py`'s LLM instantiation (ChatOllama with `streaming=True`) — changing this impacts both sync and async code.
- `config.py` paths and directory creation logic; tests and data persistence depend on these locations.

If you need more context
- Look at `README.md` for setup notes and macOS-specific fixes, especially Ollama instructions.
- Use `requirements.txt` / `pyproject.toml` for dependency versions to avoid introducing incompatible LangChain/langgraph APIs.

If anything here is unclear or you need concrete examples added, ask for feedback and I'll update this file.

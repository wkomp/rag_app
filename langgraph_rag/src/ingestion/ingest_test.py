# src/rag_app/ingest.py
import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

URLS = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
]

USER_AGENT = os.environ.get("USER_AGENT", "Mozilla/5.0 (langgraph-rag-dev)")

COLLECTION_NAME = "langgraph-rag"

def load_and_split() -> list:
    # ✅ WebBaseLoader expects a list of URLs, and headers are the reliable UA path
    loader = WebBaseLoader(
        URLS,
        header_template={"User-Agent": USER_AGENT},
    )

    docs = loader.load()
    print(f"[ingest] loaded docs: {len(docs)}")
    if not docs:
        raise RuntimeError("WebBaseLoader returned 0 docs (fetch failed).")

    # Prove we got real content (not empty strings)
    first = (docs[0].page_content or "").strip()
    print(f"[ingest] first doc chars: {len(first)}")
    print("[ingest] sample:", first[:400].replace("\n", " "))

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] total chunks: {len(chunks)}")
    if not chunks:
        raise RuntimeError("Splitter returned 0 chunks (text extraction failed).")

    return chunks
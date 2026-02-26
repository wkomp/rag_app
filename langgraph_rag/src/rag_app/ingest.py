# src/rag_app/ingest.py
import os
from typing import List

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# URLs to ingest
URLS = [
    "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
    "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
]

# Set a deterministic User-Agent
USER_AGENT = os.environ.get(
    "USER_AGENT",
    "Mozilla/5.0 (langgraph-rag-dev)",
)


def load_and_split() -> List[Document]:
    """
    Load web pages and split into chunked Documents.
    Fails loudly if anything goes wrong.
    """

    print("[ingest] starting web ingestion...")

    # ✅ WebBaseLoader expects a LIST of URLs
    loader = WebBaseLoader(
        URLS,
        header_template={"User-Agent": USER_AGENT},
    )

    docs = loader.load()
    print(f"[ingest] loaded docs: {len(docs)}")
    if not docs:
        raise RuntimeError("WebBaseLoader returned 0 documents.")

    # Prove we actually have text
    first_text = (docs[0].page_content or "").strip()
    print(f"[ingest] first doc chars: {len(first_text)}")
    if len(first_text) < 200:
        raise RuntimeError("Loaded document text is suspiciously small.")

    print(
        "[ingest] first doc sample:",
        first_text[:300].replace("\n", " "),
    )

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_documents(docs)
    print(f"[ingest] total chunks: {len(chunks)}")
    if not chunks:
        raise RuntimeError("Text splitter returned 0 chunks.")

    # Prove chunk quality
    chunk_text = (chunks[0].page_content or "").strip()
    print(f"[ingest] first chunk chars: {len(chunk_text)}")
    print(
        "[ingest] first chunk sample:",
        chunk_text[:300].replace("\n", " "),
    )

    return chunks
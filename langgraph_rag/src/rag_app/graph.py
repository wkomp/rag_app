# src/rag_app/graph.py
"""
Canonical LangGraph-based RAG pipeline with:
- Explicit graph nodes
- Streaming token output
- Document chunking + metadata
- Local Ollama (Mistral) chat model

Compatible with LangChain >=1.2.x and langgraph
"""

import asyncio

from typing import List, TypedDict
from rag_app.vectorstore import load_retriever
from langgraph.graph import StateGraph, END

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage

from rag_app.config import CHROMA_DIR, DATA_DIR


# ----------------------------
# Graph state
# ----------------------------
class RAGState(TypedDict):
    question: str
    documents: List[Document]
    answer: str


# ----------------------------
# Shared resources
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

llm = ChatOllama(
    model="mistral",
    temperature=0.0,
    streaming=True,
)


# ----------------------------
# Nodes
# ----------------------------

def retrieve_node(state: RAGState) -> RAGState:
    retriever = load_retriever(k=4)
    docs = retriever.invoke(state["question"])
    print("[graph.retrieve] retrieved:", len(docs))
    return {"documents": docs}

def generate_node(state: RAGState) -> RAGState:
    context = "\n\n".join(
        f"Source[{i}]: {doc.page_content}" for i, doc in enumerate(state["documents"])
    )

    prompt = f"""
You are a precise technical assistant.

Using the following context, answer the question in 2 concise sentences.

Context:
{context}

Question:
{state['question']}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {"answer": response.content}


# ----------------------------
# Graph builder
# ----------------------------

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


# ----------------------------
# Streaming helper for CLI
# ----------------------------
async def stream_answer(graph, question: str):
    async for event in graph.astream({"question": question}):
        if "answer" in event:
            yield event["answer"]

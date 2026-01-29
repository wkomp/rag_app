# src/rag_app/graph.py
from typing import TypedDict, List
from langchain_core.documents import Document
from langchain.chat_models import ChatOpenAI
from langgraph.graph import StateGraph
from rag_app.vectorstore import load_retriever

class RAGState(TypedDict):
    question: str
    context: List[Document]
    answer: str

retriever = load_retriever()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

async def retrieve(state: RAGState):
    docs = await retriever.aget_relevant_documents(state["question"])
    return {**state, "context": docs}

async def generate(state: RAGState):
    context = "\n\n".join(d.page_content for d in state["context"])
    prompt = f"""
Use only the following context to answer.

Context:
{context}

Question:
{state['question']}
"""
    answer = await llm.apredict(prompt)
    return {**state, "answer": answer}

def build_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)

    graph.add_edge("__start__", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "__end__")

    return graph.compile()

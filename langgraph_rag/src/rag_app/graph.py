# src/rag_app/graph.py
import os
import asyncio
from langchain_chroma import Chroma
#from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
#from langchain_community.chat_models import ChatOllama
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
#from langchain_core.schema import HumanMessage  # <-- correct for your version
from rag_app.config import CHROMA_DIR

# Minimal Document class
class Document:
    def __init__(self, page_content: str, metadata: dict = None):
        self.page_content = page_content
        self.metadata = metadata or {}

# Load documents from local "docs" folder
def load_documents():
    docs_dir = os.path.join(os.path.dirname(__file__), "docs")
    docs = []
    for root, _, files in os.walk(docs_dir):
        for f in files:
            if f.endswith(".txt"):
                with open(os.path.join(root, f), "r", encoding="utf-8") as file:
                    content = file.read()
                    docs.append(Document(page_content=content, metadata={"source": f}))
    return docs

async def retrieve(question: str, rebuild: bool = False):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    if rebuild:
        docs = load_documents()
        vectorstore.add_documents(docs)

    retriever = vectorstore.as_retriever(search_type="similarity")

    loop = asyncio.get_running_loop()
    docs = await loop.run_in_executor(
        None,
        lambda: retriever._get_relevant_documents(question, run_manager=None)
    )
    return docs

def build_graph(rebuild: bool = False):
    llm = ChatOllama(
        model="mistral:latest",
        temperature=0.0,
    )

    class SimpleGraph:
        async def astream(self, input_dict):
            question = input_dict["question"]
            docs = await retrieve(question, rebuild=rebuild)

            # Wrap the prompt in a HumanMessage object
            prompt = HumanMessage(content=f"Summarize these documents: {[d.page_content[:200] for d in docs]}")

            # generate expects a list of list of messages
            output = llm.generate([[prompt]])
            answer = output.generations[0][0].text
            yield {"answer": answer}

        async def ainvoke(self, input_dict):
            question = input_dict["question"]
            docs = await retrieve(question, rebuild=rebuild)

            prompt = HumanMessage(content=f"Summarize these documents: {[d.page_content[:200] for d in docs]}")
            output = llm.generate([[prompt]])
            answer = output.generations[0][0].text
            return {"answer": answer, "source_documents": docs}

    return SimpleGraph()

if __name__ == "__main__":
    print("Graph initialized successfully")
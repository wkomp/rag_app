# src/rag_app/vectorstore.py
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
#depracated
#from langchain_community.embeddings import HuggingFaceEmbeddings
#from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from rag_app.config import CHROMA_DIR

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "langgraph-rag"

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={
        "device": "mps" # falls back to cpu automatically
        },
        encode_kwargs={
        "normalize_embeddings": True
        }
    )
# def get_embeddings():
#    return HuggingFaceEmbeddings(
#        model_name=EMBEDDING_MODEL_NAME,
#        model_kwargs={"device": "cpu"},
#        encode_kwargs={"normalize_embeddings": True},
#    )

"""def build_vectorstore(documents):
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    return Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
"""

def build_vectorstore(documents):
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()

    vectordb = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    print("[build_vectorstore] persist dir:", CHROMA_DIR)
    print("[build_vectorstore] collection:", COLLECTION_NAME)
    print("[build_vectorstore] count:", vectordb._collection.count())
    return vectordb

def load_retriever(k: int = 4):
    embeddings = get_embeddings()
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,  # ✅ critical
    )
    print("[load_retriever] persist dir:", CHROMA_DIR)
    print("[load_retriever] collection:", COLLECTION_NAME)
    print("[load_retriever] count:", vectorstore._collection.count())
    return vectorstore.as_retriever(search_kwargs={"k": k})

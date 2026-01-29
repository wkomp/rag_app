from src.rag_app.ingest import load_and_split
from src.rag_app.vectorstore import build_vectorstore

docs = load_and_split()
build_vectorstore(docs)
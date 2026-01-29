import os
from rag_app.bootstrap import *
from sys import path
from rag_app.ingest import load_and_split
from rag_app.vectorstore import build_vectorstore
from dotenv import load_dotenv

load_dotenv()  # this ensures Spark vars are ignored
docs = load_and_split()
build_vectorstore(docs)

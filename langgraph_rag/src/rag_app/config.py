# src/rag_app/config.py
import os

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Project root: langgraph_rag/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = str(DATA_DIR / "chroma")

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
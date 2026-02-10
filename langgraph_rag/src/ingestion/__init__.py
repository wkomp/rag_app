# src/ingestion/__init__.py
"""
Document Ingestion Module for RAG Applications

This module provides robust document ingestion from multiple sources:
- Web URLs
- Local files (PDF, DOCX, TXT, etc.)
- Directories
- Google Drive
- AWS S3
- arXiv papers

Usage:
    from ingestion import DocumentIngestor
    
    ingestor = DocumentIngestor(chunk_size=500)
    ingestor.add_web_source("https://example.com")
    documents = ingestor.ingest_all()
"""

from .ingest_app import (
    DocumentIngestor,
    DocumentSource,
    SourceType,
    load_and_split
)

__version__ = "1.0.0"

__all__ = [
    'DocumentIngestor',
    'DocumentSource',
    'SourceType',
    'load_and_split'
]

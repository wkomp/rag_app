#!/usr/bin/env python3
"""
SIMPLEST POSSIBLE EXAMPLE
=========================

Just 5 lines of code to test ingestion.
Run: python simple_test.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingestion import DocumentIngestor

# Create ingestor
ingestor = DocumentIngestor(chunk_size=300)

# Add a simple web page
ingestor.add_web_source("https://example.com")

# Process it
documents = ingestor.ingest_all()

# Show results
print(f"✅ Success! Processed {len(documents)} chunks")
print(f"\n📄 First chunk:\n{documents[0].page_content[:200]}...")
print(f"\n📊 Total characters: {sum(len(d.page_content) for d in documents)}")

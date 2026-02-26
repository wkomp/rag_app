#!/usr/bin/env python3
"""
SIMPLE TEST - No Installation Required
=======================================

This version works without installing the package.
Just run directly: python src/ingestion/examples/simple_test.py
"""

import sys
from pathlib import Path

# Add src to path - this works whether running as module or script
current_file = Path(__file__).resolve()
src_dir = current_file.parent.parent.parent.parent  # examples -> ingestion -> src

# Only add if not already there
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# sample web url 
sample_web_url = 'https://lilianweng.github.io/posts/2024-07-07-hallucination/'

# Now import works
from ingestion import DocumentIngestor

def main():
    # Create ingestor
    ingestor = DocumentIngestor(chunk_size=300)
    
    # Add a simple web page
    ingestor.add_web_source(sample_web_url)
    
    # Process it
    print(f"📥 Ingesting {sample_web_url}")
    documents = ingestor.ingest_all()
    
    # Show results
    print(f"\n✅ Success! Processed {len(documents)} chunks")
    print(f"\n📄 First chunk:\n{documents[0].page_content[:200]}...")
    print(f"\n📊 Total characters: {sum(len(d.page_content) for d in documents)}")

if __name__ == "__main__":
    main()
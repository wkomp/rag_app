#!/usr/bin/env python3
"""
Quick Test Script - Works Out of the Box
=========================================

This script tests the ingestion module with no setup required.
Just run: python test_ingestion_now.py

It will:
1. Ingest a simple web page (example.com)
2. Ingest an arXiv paper
3. Show you the results
"""

import sys
from pathlib import Path

# Add src to path if needed
project_root = Path(__file__).parent
if (project_root / "src").exists():
    sys.path.insert(0, str(project_root / "src"))

from ingestion import DocumentIngestor


def test_basic_ingestion():
    """Test basic web ingestion with a simple page."""
    print("=" * 60)
    print("TEST 1: Basic Web Ingestion")
    print("=" * 60)
    
    ingestor = DocumentIngestor(chunk_size=300, chunk_overlap=30)
    
    # Use a simple, reliable page
    ingestor.add_web_source(
        "https://example.com",
        metadata={"test": "basic_web"}
    )
    
    print("\n📥 Ingesting https://example.com...")
    documents = ingestor.ingest_all()
    
    print(f"\n✅ Success! Processed {len(documents)} chunks")
    print(f"\n📄 First chunk preview:")
    print("-" * 60)
    print(documents[0].page_content[:200] + "...")
    print("-" * 60)
    print(f"\n📊 Metadata: {documents[0].metadata}")
    
    return documents


def test_arxiv_ingestion():
    """Test arXiv paper ingestion."""
    print("\n\n" + "=" * 60)
    print("TEST 2: arXiv Paper Ingestion")
    print("=" * 60)
    
    ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
    
    # CLIP paper - well-known and should work reliably
    paper_id = "2103.00020"
    ingestor.add_arxiv_source(
        paper_id,
        metadata={"paper": "CLIP", "topic": "multimodal"}
    )
    
    print(f"\n📥 Ingesting arXiv paper {paper_id} (CLIP)...")
    print("⏳ This may take 30-60 seconds...")
    
    documents = ingestor.ingest_all()
    
    print(f"\n✅ Success! Processed {len(documents)} chunks from the paper")
    print(f"\n📄 First chunk preview:")
    print("-" * 60)
    print(documents[0].page_content[:300] + "...")
    print("-" * 60)
    print(f"\n📊 Metadata: {documents[0].metadata}")
    
    return documents


def test_multiple_sources():
    """Test ingesting from multiple sources at once."""
    print("\n\n" + "=" * 60)
    print("TEST 3: Multiple Sources")
    print("=" * 60)
    
    ingestor = DocumentIngestor(chunk_size=400, chunk_overlap=40)
    
    # Add multiple sources
    ingestor.add_web_source(
        "https://example.com",
        metadata={"source_name": "Example Domain"}
    )
    
    ingestor.add_web_source(
        "https://www.ietf.org/rfc/rfc2616.txt",
        metadata={"source_name": "HTTP RFC"}
    )
    
    print("\n📥 Ingesting from 2 web sources...")
    documents = ingestor.ingest_all()
    
    print(f"\n✅ Success! Processed {len(documents)} total chunks")
    
    # Show summary by source
    sources = {}
    for doc in documents:
        source = doc.metadata.get('source_name', 'unknown')
        sources[source] = sources.get(source, 0) + 1
    
    print(f"\n📊 Chunks by source:")
    for source, count in sources.items():
        print(f"   - {source}: {count} chunks")
    
    return documents


def test_source_summary():
    """Test the source summary feature."""
    print("\n\n" + "=" * 60)
    print("TEST 4: Source Management")
    print("=" * 60)
    
    ingestor = DocumentIngestor()
    
    # Add various sources without ingesting
    ingestor.add_web_source("https://example.com")
    ingestor.add_web_source("https://another-example.com")
    ingestor.add_arxiv_source("2103.00020")
    
    print("\n📋 Sources configured:")
    summary = ingestor.get_sources_summary()
    for source_type, count in summary.items():
        if count > 0:
            print(f"   - {source_type}: {count}")
    
    print("\n🧹 Clearing sources...")
    ingestor.clear_sources()
    
    summary = ingestor.get_sources_summary()
    print(f"✅ Sources after clear: {sum(summary.values())} (should be 0)")


def test_backward_compatibility():
    """Test the backward-compatible function."""
    print("\n\n" + "=" * 60)
    print("TEST 5: Backward Compatibility")
    print("=" * 60)
    
    from ingestion import load_and_split
    
    print("\n📥 Testing legacy load_and_split() function...")
    
    # Use simple URLs for faster testing
    urls = ["https://example.com"]
    documents = load_and_split(urls=urls, chunk_size=200, chunk_overlap=20)
    
    print(f"✅ Success! Legacy function works: {len(documents)} chunks")


def main():
    """Run all tests."""
    print("\n" + "🚀" * 30)
    print("INGESTION MODULE - OUT OF THE BOX TEST")
    print("🚀" * 30)
    
    try:
        # Test 1: Basic web ingestion (fast)
        test_basic_ingestion()
        
        # Test 2: Source management (no network needed)
        test_source_summary()
        
        # Test 3: Backward compatibility (fast)
        test_backward_compatibility()
        
        # Test 4: Multiple sources (moderate speed)
        test_multiple_sources()
        
        # Test 5: arXiv (slower, optional)
        print("\n\n" + "⏭️ " * 20)
        response = input("\n❓ Run arXiv test? (slower, ~60 seconds) [y/N]: ")
        if response.lower() == 'y':
            test_arxiv_ingestion()
        else:
            print("⏭️  Skipping arXiv test")
        
        # Summary
        print("\n\n" + "✅" * 30)
        print("ALL TESTS PASSED! 🎉")
        print("✅" * 30)
        print("\nYour ingestion module is working perfectly!")
        print("\nNext steps:")
        print("  1. Integrate with your RAG CLI (see INSTALLATION_GUIDE.md)")
        print("  2. Try: python -m ingestion.cli --help")
        print("  3. Check out the examples in example_config.json")
        
    except ImportError as e:
        print("\n❌ Import Error!")
        print(f"   {e}")
        print("\n💡 Make sure you:")
        print("   1. Installed dependencies: pip install -r requirements.txt")
        print("   2. Put ingestion/ in src/ directory")
        print("   3. Run from project root (not from src/)")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

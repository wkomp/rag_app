#!/usr/bin/env python3
"""
REALISTIC RAG WORKFLOW EXAMPLE
===============================

This shows how you'd actually use the ingestion module in a RAG app.
It ingests documents and creates a vector store.

Run: python realistic_example.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ingestion import DocumentIngestor


def build_knowledge_base():
    """
    Example: Building a knowledge base about AI topics.
    This is how you'd actually use it in your RAG app.
    """
    
    print("🤖 Building AI Knowledge Base")
    print("=" * 60)
    
    # Initialize with your preferred chunk settings
    ingestor = DocumentIngestor(
        chunk_size=500,      # Good for most RAG applications
        chunk_overlap=50     # Ensures context continuity
    )
    
    # Add sources with metadata (helps with filtering later)
    print("\n📥 Adding sources...")
    
    # AI Safety blog posts
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
        metadata={
            "category": "AI Safety",
            "author": "Lilian Weng",
            "topic": "Reward Hacking",
            "date": "2024-11-28"
        }
    )
    
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
        metadata={
            "category": "AI Safety", 
            "author": "Lilian Weng",
            "topic": "Hallucination",
            "date": "2024-07-07"
        }
    )
    
    # arXiv paper
    ingestor.add_arxiv_source(
        "2103.00020",  # CLIP paper
        metadata={
            "category": "Research Paper",
            "topic": "Multimodal Learning",
            "venue": "arXiv"
        }
    )
    
    # Show what we're ingesting
    summary = ingestor.get_sources_summary()
    print(f"\n📊 Sources configured:")
    for source_type, count in summary.items():
        if count > 0:
            print(f"   - {source_type}: {count}")
    
    # Process all documents
    print("\n⚙️  Processing documents...")
    print("   (This may take 1-2 minutes for arXiv download)")
    
    documents = ingestor.ingest_all()
    
    print(f"\n✅ Processed {len(documents)} document chunks")
    
    # Show statistics
    print(f"\n📈 Statistics:")
    total_chars = sum(len(doc.page_content) for doc in documents)
    avg_chunk_size = total_chars // len(documents)
    print(f"   - Total characters: {total_chars:,}")
    print(f"   - Average chunk size: {avg_chunk_size:,}")
    
    # Group by category
    categories = {}
    for doc in documents:
        cat = doc.metadata.get('category', 'Unknown')
        categories[cat] = categories.get(cat, 0) + 1
    
    print(f"\n📚 Chunks by category:")
    for cat, count in categories.items():
        print(f"   - {cat}: {count}")
    
    return documents


def save_to_vector_store(documents):
    """
    Save documents to a vector store (FAISS example).
    Uncomment if you have OpenAI API key set up.
    """
    
    print(f"\n💾 Saving to vector store...")
    
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings
        
        # Create embeddings and vector store
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.from_documents(documents, embeddings)
        
        # Save locally
        vectorstore.save_local("./my_knowledge_base")
        
        print(f"✅ Vector store saved to ./my_knowledge_base")
        print(f"\n🔍 You can now query it like:")
        print(f"   from langchain_community.vectorstores import FAISS")
        print(f"   vs = FAISS.load_local('./my_knowledge_base', embeddings)")
        print(f"   results = vs.similarity_search('What is reward hacking?')")
        
    except ImportError:
        print(f"⚠️  Skipping vector store (OpenAI not configured)")
        print(f"\n💡 To enable vector storage:")
        print(f"   1. pip install openai")
        print(f"   2. export OPENAI_API_KEY='your-key'")
        print(f"   3. Run this script again")
        
        # Alternative: Save as JSON for later
        import json
        output_file = "knowledge_base.json"
        
        data = [
            {
                'content': doc.page_content,
                'metadata': doc.metadata
            }
            for doc in documents
        ]
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n💾 Saved as JSON instead: {output_file}")


def query_example(vectorstore_path="./my_knowledge_base"):
    """
    Example of querying the vector store.
    Only works if vector store was created successfully.
    """
    
    if not Path(vectorstore_path).exists():
        print(f"\n⚠️  Vector store not found at {vectorstore_path}")
        return
    
    print(f"\n🔍 Example: Querying the knowledge base")
    print("=" * 60)
    
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_openai import OpenAIEmbeddings
        
        # Load vector store
        embeddings = OpenAIEmbeddings()
        vectorstore = FAISS.load_local(
            vectorstore_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        
        # Example queries
        queries = [
            "What is reward hacking?",
            "How do language models hallucinate?",
            "What is CLIP?"
        ]
        
        for query in queries:
            print(f"\n❓ Query: {query}")
            results = vectorstore.similarity_search(query, k=2)
            
            print(f"📄 Top result:")
            print(f"   {results[0].page_content[:150]}...")
            print(f"   Source: {results[0].metadata.get('topic', 'Unknown')}")
        
    except Exception as e:
        print(f"⚠️  Could not query: {e}")


def main():
    """Run the complete example."""
    
    print("\n" + "🚀" * 30)
    print("REALISTIC RAG WORKFLOW EXAMPLE")
    print("🚀" * 30 + "\n")
    
    # Step 1: Build knowledge base
    documents = build_knowledge_base()
    
    # Step 2: Save to vector store (optional)
    save_to_vector_store(documents)
    
    # Step 3: Query example (optional)
    # query_example()
    
    print("\n" + "✅" * 30)
    print("EXAMPLE COMPLETE!")
    print("✅" * 30)
    
    print("\n📚 What you learned:")
    print("   ✓ How to configure the ingestor")
    print("   ✓ How to add sources with metadata")
    print("   ✓ How to process documents")
    print("   ✓ How to integrate with vector stores")
    
    print("\n🎯 Next steps:")
    print("   1. Customize the sources for your use case")
    print("   2. Integrate with your RAG CLI")
    print("   3. Set up your vector store")
    print("   4. Build your query/chat interface")


if __name__ == "__main__":
    main()

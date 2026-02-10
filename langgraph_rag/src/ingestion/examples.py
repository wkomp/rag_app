#!/usr/bin/env python3
# examples/basic_usage.py
"""
Basic usage examples for the document ingestion app.
"""

from ingest_app import DocumentIngestor

def example_web_ingestion():
    """Example: Ingest blog posts from the web."""
    print("=== Web Ingestion Example ===")
    
    ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
    
    # Add multiple web sources
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
        metadata={"topic": "reward_hacking", "author": "Lilian Weng"}
    )
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
        metadata={"topic": "hallucination", "author": "Lilian Weng"}
    )
    
    # Ingest all
    documents = ingestor.ingest_all()
    
    print(f"Total chunks: {len(documents)}")
    print(f"First chunk metadata: {documents[0].metadata}")
    print(f"First chunk preview: {documents[0].page_content[:200]}...")
    

def example_arxiv_ingestion():
    """Example: Ingest research papers from arXiv."""
    print("\n=== arXiv Ingestion Example ===")
    
    ingestor = DocumentIngestor(chunk_size=1000, chunk_overlap=100)
    
    # Add arXiv papers
    ingestor.add_arxiv_source(
        "2103.00020",  # CLIP paper
        metadata={"topic": "multimodal", "year": 2021}
    )
    
    documents = ingestor.ingest_all()
    
    print(f"Total chunks from paper: {len(documents)}")
    print(f"Metadata: {documents[0].metadata}")


def example_local_files():
    """Example: Ingest local PDF files."""
    print("\n=== Local File Ingestion Example ===")
    
    ingestor = DocumentIngestor()
    
    # Add local files (replace with your actual file paths)
    try:
        ingestor.add_local_file(
            "/path/to/your/document.pdf",
            metadata={"department": "research", "year": 2024}
        )
        
        documents = ingestor.ingest_all()
        print(f"Processed {len(documents)} chunks from local file")
    except FileNotFoundError:
        print("Please update the file path in this example")


def example_directory_ingestion():
    """Example: Ingest all PDFs from a directory."""
    print("\n=== Directory Ingestion Example ===")
    
    ingestor = DocumentIngestor()
    
    try:
        # Add directory (replace with your actual directory)
        ingestor.add_directory(
            "/path/to/your/documents",
            glob_pattern="**/*.pdf",
            metadata={"source": "company_docs"}
        )
        
        documents = ingestor.ingest_all()
        print(f"Processed {len(documents)} chunks from directory")
        
        # Group by source file
        by_file = {}
        for doc in documents:
            file_path = doc.metadata.get('file_path', 'unknown')
            by_file[file_path] = by_file.get(file_path, 0) + 1
        
        print("\nChunks per file:")
        for file_path, count in by_file.items():
            print(f"  {file_path}: {count} chunks")
            
    except NotADirectoryError:
        print("Please update the directory path in this example")


def example_mixed_sources():
    """Example: Combine multiple source types."""
    print("\n=== Mixed Sources Example ===")
    
    ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
    
    # Web sources
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
        metadata={"source_category": "blog"}
    )
    
    # arXiv sources
    ingestor.add_arxiv_source(
        "2103.00020",
        metadata={"source_category": "paper"}
    )
    
    # Process all
    documents = ingestor.ingest_all()
    
    # Analyze by source type
    summary = ingestor.get_sources_summary()
    print(f"\nSources summary: {summary}")
    print(f"Total chunks: {len(documents)}")
    
    # Group chunks by source category
    by_category = {}
    for doc in documents:
        category = doc.metadata.get('source_category', 'unknown')
        by_category[category] = by_category.get(category, 0) + 1
    
    print("\nChunks by category:")
    for category, count in by_category.items():
        print(f"  {category}: {count} chunks")


def example_custom_metadata():
    """Example: Use custom metadata for filtering."""
    print("\n=== Custom Metadata Example ===")
    
    ingestor = DocumentIngestor()
    
    # Add sources with rich metadata
    ingestor.add_web_source(
        "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
        metadata={
            "author": "Lilian Weng",
            "topic": "reinforcement_learning",
            "difficulty": "advanced",
            "estimated_read_time": 15
        }
    )
    
    documents = ingestor.ingest_all()
    
    # Filter documents by metadata
    advanced_docs = [
        d for d in documents 
        if d.metadata.get('difficulty') == 'advanced'
    ]
    
    print(f"Total chunks: {len(documents)}")
    print(f"Advanced chunks: {len(advanced_docs)}")
    print(f"Sample metadata: {documents[0].metadata}")


def example_s3_ingestion():
    """Example: Ingest from S3 (requires boto3 and AWS credentials)."""
    print("\n=== S3 Ingestion Example ===")
    
    ingestor = DocumentIngestor()
    
    try:
        # Add S3 file
        ingestor.add_s3_file(
            bucket="my-document-bucket",
            key="research/paper.pdf",
            region_name="us-east-1",
            metadata={"cloud_storage": "s3"}
        )
        
        documents = ingestor.ingest_all()
        print(f"Processed {len(documents)} chunks from S3")
    except Exception as e:
        print(f"S3 example failed (expected if not configured): {e}")


def example_reuse_ingestor():
    """Example: Reuse ingestor for multiple batches."""
    print("\n=== Reuse Ingestor Example ===")
    
    ingestor = DocumentIngestor()
    
    # First batch
    print("Processing first batch...")
    ingestor.add_web_source("https://lilianweng.github.io/posts/2024-11-28-reward-hacking/")
    batch1 = ingestor.ingest_all()
    print(f"Batch 1: {len(batch1)} chunks")
    
    # Clear and process second batch
    print("\nProcessing second batch...")
    ingestor.clear_sources()
    ingestor.add_web_source("https://lilianweng.github.io/posts/2024-07-07-hallucination/")
    batch2 = ingestor.ingest_all()
    print(f"Batch 2: {len(batch2)} chunks")
    
    # Combine batches
    all_documents = batch1 + batch2
    print(f"\nTotal across batches: {len(all_documents)} chunks")


if __name__ == "__main__":
    # Run all examples
    example_web_ingestion()
    example_arxiv_ingestion()
    # example_local_files()  # Uncomment and update paths
    # example_directory_ingestion()  # Uncomment and update paths
    example_mixed_sources()
    example_custom_metadata()
    # example_s3_ingestion()  # Uncomment if you have S3 configured
    example_reuse_ingestor()
    
    print("\n=== All examples completed! ===")

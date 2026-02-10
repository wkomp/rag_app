# src/rag_app/api.py
"""
REST API for document ingestion service.
Provides endpoints to add sources and trigger ingestion.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from typing import Dict, List
import logging

from ingest_app import DocumentIngestor, SourceType

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Global ingestor instance (in production, use a proper job queue)
ingestor = DocumentIngestor()


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({"status": "healthy"}), 200


@app.route('/sources/summary', methods=['GET'])
def get_sources_summary():
    """Get summary of configured sources."""
    summary = ingestor.get_sources_summary()
    return jsonify({
        "summary": summary,
        "total_sources": sum(summary.values())
    }), 200


@app.route('/sources/clear', methods=['POST'])
def clear_sources():
    """Clear all configured sources."""
    ingestor.clear_sources()
    return jsonify({"message": "All sources cleared"}), 200


@app.route('/sources/web', methods=['POST'])
def add_web_source():
    """
    Add a web URL source.
    
    Request body:
    {
        "url": "https://example.com/article",
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    url = data.get('url')
    metadata = data.get('metadata', {})
    
    if not url:
        return jsonify({"error": "URL is required"}), 400
    
    try:
        ingestor.add_web_source(url, metadata)
        return jsonify({
            "message": "Web source added successfully",
            "url": url
        }), 201
    except Exception as e:
        logger.error(f"Error adding web source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/sources/local', methods=['POST'])
def add_local_source():
    """
    Add a local file source.
    
    Request body:
    {
        "path": "/path/to/file.pdf",
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    path = data.get('path')
    metadata = data.get('metadata', {})
    
    if not path:
        return jsonify({"error": "File path is required"}), 400
    
    try:
        ingestor.add_local_file(path, metadata)
        return jsonify({
            "message": "Local file source added successfully",
            "path": path
        }), 201
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.error(f"Error adding local source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/sources/directory', methods=['POST'])
def add_directory_source():
    """
    Add a directory source.
    
    Request body:
    {
        "path": "/path/to/directory",
        "glob_pattern": "**/*.pdf",  // optional, default: **/*
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    path = data.get('path')
    glob_pattern = data.get('glob_pattern', '**/*')
    metadata = data.get('metadata', {})
    
    if not path:
        return jsonify({"error": "Directory path is required"}), 400
    
    try:
        ingestor.add_directory(path, glob_pattern, metadata)
        return jsonify({
            "message": "Directory source added successfully",
            "path": path,
            "glob_pattern": glob_pattern
        }), 201
    except NotADirectoryError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        logger.error(f"Error adding directory source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/sources/arxiv', methods=['POST'])
def add_arxiv_source():
    """
    Add an arXiv source.
    
    Request body:
    {
        "arxiv_id": "2103.00020",
        "load_max_docs": 1,  // optional, default: 1
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    arxiv_id = data.get('arxiv_id')
    load_max_docs = data.get('load_max_docs', 1)
    metadata = data.get('metadata', {})
    
    if not arxiv_id:
        return jsonify({"error": "arXiv ID is required"}), 400
    
    try:
        ingestor.add_arxiv_source(arxiv_id, load_max_docs, metadata)
        return jsonify({
            "message": "arXiv source added successfully",
            "arxiv_id": arxiv_id
        }), 201
    except Exception as e:
        logger.error(f"Error adding arXiv source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/sources/s3', methods=['POST'])
def add_s3_source():
    """
    Add an S3 source.
    
    Request body:
    {
        "bucket": "my-bucket",
        "key": "path/to/file.pdf",
        "aws_access_key_id": "...",  // optional
        "aws_secret_access_key": "...",  // optional
        "region_name": "us-east-1",  // optional
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    bucket = data.get('bucket')
    key = data.get('key')
    aws_access_key_id = data.get('aws_access_key_id')
    aws_secret_access_key = data.get('aws_secret_access_key')
    region_name = data.get('region_name')
    metadata = data.get('metadata', {})
    
    if not bucket or not key:
        return jsonify({"error": "Bucket and key are required"}), 400
    
    try:
        ingestor.add_s3_file(
            bucket, key,
            aws_access_key_id, aws_secret_access_key,
            region_name, metadata
        )
        return jsonify({
            "message": "S3 source added successfully",
            "bucket": bucket,
            "key": key
        }), 201
    except Exception as e:
        logger.error(f"Error adding S3 source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/sources/gdrive', methods=['POST'])
def add_gdrive_source():
    """
    Add a Google Drive source.
    
    Request body:
    {
        "file_id": "1234567890abcdef",
        "credentials_path": "/path/to/credentials.json",  // optional
        "metadata": {"key": "value"}  // optional
    }
    """
    data = request.json
    file_id = data.get('file_id')
    credentials_path = data.get('credentials_path')
    metadata = data.get('metadata', {})
    
    if not file_id:
        return jsonify({"error": "File ID is required"}), 400
    
    try:
        ingestor.add_google_drive_file(file_id, credentials_path, metadata)
        return jsonify({
            "message": "Google Drive source added successfully",
            "file_id": file_id
        }), 201
    except Exception as e:
        logger.error(f"Error adding Google Drive source: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/ingest', methods=['POST'])
def ingest_documents():
    """
    Trigger document ingestion for all configured sources.
    
    Request body (optional):
    {
        "chunk_size": 500,
        "chunk_overlap": 50
    }
    
    Returns processed document chunks.
    """
    data = request.json or {}
    
    # Update chunking parameters if provided
    if 'chunk_size' in data:
        ingestor.chunk_size = data['chunk_size']
    if 'chunk_overlap' in data:
        ingestor.chunk_overlap = data['chunk_overlap']
    
    try:
        documents = ingestor.ingest_all()
        
        # Convert documents to JSON-serializable format
        result = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]
        
        return jsonify({
            "message": "Documents ingested successfully",
            "total_chunks": len(result),
            "chunks": result
        }), 200
        
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/ingest/batch', methods=['POST'])
def ingest_batch():
    """
    Add sources and ingest in a single request.
    
    Request body:
    {
        "sources": [
            {"type": "web", "url": "https://example.com"},
            {"type": "arxiv", "arxiv_id": "2103.00020"},
            ...
        ],
        "chunk_size": 500,  // optional
        "chunk_overlap": 50  // optional
    }
    """
    data = request.json
    sources = data.get('sources', [])
    chunk_size = data.get('chunk_size', 500)
    chunk_overlap = data.get('chunk_overlap', 50)
    
    if not sources:
        return jsonify({"error": "No sources provided"}), 400
    
    # Create new ingestor for this batch
    batch_ingestor = DocumentIngestor(chunk_size, chunk_overlap)
    
    # Add all sources
    for source in sources:
        source_type = source.get('type')
        
        try:
            if source_type == 'web':
                batch_ingestor.add_web_source(
                    source['url'],
                    source.get('metadata')
                )
            elif source_type == 'local':
                batch_ingestor.add_local_file(
                    source['path'],
                    source.get('metadata')
                )
            elif source_type == 'directory':
                batch_ingestor.add_directory(
                    source['path'],
                    source.get('glob_pattern', '**/*'),
                    source.get('metadata')
                )
            elif source_type == 'arxiv':
                batch_ingestor.add_arxiv_source(
                    source['arxiv_id'],
                    source.get('load_max_docs', 1),
                    source.get('metadata')
                )
            elif source_type == 's3':
                batch_ingestor.add_s3_file(
                    source['bucket'],
                    source['key'],
                    source.get('aws_access_key_id'),
                    source.get('aws_secret_access_key'),
                    source.get('region_name'),
                    source.get('metadata')
                )
            elif source_type == 'gdrive':
                batch_ingestor.add_google_drive_file(
                    source['file_id'],
                    source.get('credentials_path'),
                    source.get('metadata')
                )
            else:
                return jsonify({
                    "error": f"Unknown source type: {source_type}"
                }), 400
                
        except Exception as e:
            return jsonify({
                "error": f"Error adding source: {str(e)}"
            }), 400
    
    # Ingest all documents
    try:
        documents = batch_ingestor.ingest_all()
        
        result = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in documents
        ]
        
        return jsonify({
            "message": "Batch ingestion completed successfully",
            "total_sources": len(sources),
            "total_chunks": len(result),
            "chunks": result
        }), 200
        
    except Exception as e:
        logger.error(f"Error during batch ingestion: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)

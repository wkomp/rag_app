#!/usr/bin/env python3
# src/rag_app/cli.py
"""
Command-line interface for document ingestion.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from ingest_app import DocumentIngestor, SourceType, logger


def load_config(config_path: str) -> dict:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def save_documents(documents: List, output_path: str, format: str = 'json'):
    """Save processed documents to file."""
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if format == 'json':
        data = [
            {
                'content': doc.page_content,
                'metadata': doc.metadata
            }
            for doc in documents
        ]
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
    else:
        # Plain text format
        with open(output_path, 'w') as f:
            for i, doc in enumerate(documents):
                f.write(f"--- Document {i+1} ---\n")
                f.write(f"Metadata: {doc.metadata}\n\n")
                f.write(doc.page_content)
                f.write("\n\n")


def main():
    parser = argparse.ArgumentParser(
        description='Ingest documents from multiple sources for RAG applications'
    )
    
    # Global options
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=500,
        help='Maximum size of text chunks (default: 500)'
    )
    parser.add_argument(
        '--chunk-overlap',
        type=int,
        default=50,
        help='Overlap between chunks (default: 50)'
    )
    parser.add_argument(
        '--output',
        type=str,
        help='Output file path for processed documents'
    )
    parser.add_argument(
        '--output-format',
        choices=['json', 'txt'],
        default='json',
        help='Output format (default: json)'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to JSON configuration file with sources'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    # Source-specific options
    parser.add_argument(
        '--web',
        nargs='+',
        metavar='URL',
        help='Web URLs to ingest'
    )
    parser.add_argument(
        '--local',
        nargs='+',
        metavar='PATH',
        help='Local files to ingest'
    )
    parser.add_argument(
        '--directory',
        type=str,
        metavar='PATH',
        help='Directory to ingest (all files)'
    )
    parser.add_argument(
        '--glob',
        type=str,
        default='**/*',
        help='Glob pattern for directory ingestion (default: **/*)'
    )
    parser.add_argument(
        '--arxiv',
        nargs='+',
        metavar='ID',
        help='arXiv paper IDs to ingest'
    )
    parser.add_argument(
        '--s3',
        nargs='+',
        metavar='BUCKET/KEY',
        help='S3 objects to ingest (format: bucket/key)'
    )
    parser.add_argument(
        '--gdrive',
        nargs='+',
        metavar='FILE_ID',
        help='Google Drive file IDs to ingest'
    )
    parser.add_argument(
        '--gdrive-credentials',
        type=str,
        help='Path to Google Drive credentials JSON'
    )
    
    args = parser.parse_args()
    
    # Configure logging
    if args.verbose:
        logger.setLevel('DEBUG')
    
    # Initialize ingestor
    ingestor = DocumentIngestor(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap
    )
    
    # Load from config file if provided
    if args.config:
        try:
            config = load_config(args.config)
            
            # Add sources from config
            for source in config.get('sources', []):
                source_type = source.get('type')
                
                if source_type == 'web':
                    ingestor.add_web_source(source['url'], source.get('metadata'))
                elif source_type == 'local':
                    ingestor.add_local_file(source['path'], source.get('metadata'))
                elif source_type == 'directory':
                    ingestor.add_directory(
                        source['path'],
                        source.get('glob', '**/*'),
                        source.get('metadata')
                    )
                elif source_type == 'arxiv':
                    ingestor.add_arxiv_source(
                        source['id'],
                        source.get('load_max_docs', 1),
                        source.get('metadata')
                    )
                elif source_type == 's3':
                    ingestor.add_s3_file(
                        source['bucket'],
                        source['key'],
                        source.get('aws_access_key_id'),
                        source.get('aws_secret_access_key'),
                        source.get('region_name'),
                        source.get('metadata')
                    )
                elif source_type == 'google_drive':
                    ingestor.add_google_drive_file(
                        source['file_id'],
                        source.get('credentials_path'),
                        source.get('metadata')
                    )
                    
        except Exception as e:
            logger.error(f"Error loading config file: {e}")
            sys.exit(1)
    
    # Add sources from command-line arguments
    if args.web:
        for url in args.web:
            ingestor.add_web_source(url)
            
    if args.local:
        for path in args.local:
            try:
                ingestor.add_local_file(path)
            except FileNotFoundError as e:
                logger.error(e)
                sys.exit(1)
                
    if args.directory:
        try:
            ingestor.add_directory(args.directory, args.glob)
        except NotADirectoryError as e:
            logger.error(e)
            sys.exit(1)
            
    if args.arxiv:
        for arxiv_id in args.arxiv:
            ingestor.add_arxiv_source(arxiv_id)
            
    if args.s3:
        for s3_path in args.s3:
            try:
                bucket, key = s3_path.split('/', 1)
                ingestor.add_s3_file(bucket, key)
            except ValueError:
                logger.error(f"Invalid S3 path format: {s3_path}. Use: bucket/key")
                sys.exit(1)
                
    if args.gdrive:
        for file_id in args.gdrive:
            ingestor.add_google_drive_file(file_id, args.gdrive_credentials)
    
    # Check if any sources were added
    summary = ingestor.get_sources_summary()
    total_sources = sum(summary.values())
    
    if total_sources == 0:
        logger.error("No sources specified. Use --help for usage information.")
        sys.exit(1)
    
    # Display summary
    logger.info("Sources to ingest:")
    for source_type, count in summary.items():
        if count > 0:
            logger.info(f"  {source_type}: {count}")
    
    # Ingest documents
    try:
        documents = ingestor.ingest_all()
        
        if not documents:
            logger.warning("No documents were processed")
            sys.exit(0)
        
        logger.info(f"Successfully processed {len(documents)} document chunks")
        
        # Save to file if output path specified
        if args.output:
            save_documents(documents, args.output, args.output_format)
            logger.info(f"Documents saved to {args.output}")
        
        # Print summary statistics
        total_chars = sum(len(doc.page_content) for doc in documents)
        logger.info(f"Total characters: {total_chars:,}")
        logger.info(f"Average chunk size: {total_chars // len(documents):,}")
        
    except Exception as e:
        logger.error(f"Error during ingestion: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()

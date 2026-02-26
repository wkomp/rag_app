# src/rag_app/ingest_integration.py
"""
Integration layer between ingestion service and RAG application.
Use this to add ingestion commands to your existing RAG CLI.
"""

import click
from pathlib import Path
import json
from typing import List, Optional
from langchain.schema import Document

# Import the ingestion system
from ingestion.ingest_app import DocumentIngestor


class RAGIngestionManager:
    """
    Manages document ingestion for RAG application.
    Handles ingestion + vector store updates in one flow.
    """
    
    def __init__(self, vector_store_path: str = "./vectorstore", chunk_size: int = 500):
        self.vector_store_path = Path(vector_store_path)
        self.chunk_size = chunk_size
        self.ingestor = DocumentIngestor(chunk_size=chunk_size)
        
    def ingest_and_index(
        self,
        urls: Optional[List[str]] = None,
        files: Optional[List[str]] = None,
        arxiv_ids: Optional[List[str]] = None,
        s3_files: Optional[List[tuple]] = None,
        config_file: Optional[str] = None,
        rebuild: bool = False
    ) -> int:
        """
        Ingest documents and update vector store.
        
        Returns:
            Number of document chunks processed
        """
        
        # Add sources from config file if provided
        if config_file:
            self._load_from_config(config_file)
        
        # Add sources from parameters
        if urls:
            for url in urls:
                self.ingestor.add_web_source(url)
                
        if files:
            for file_path in files:
                self.ingestor.add_local_file(file_path)
                
        if arxiv_ids:
            for arxiv_id in arxiv_ids:
                self.ingestor.add_arxiv_source(arxiv_id)
                
        if s3_files:
            for bucket, key in s3_files:
                self.ingestor.add_s3_file(bucket, key)
        
        # Process documents
        documents = self.ingestor.ingest_all()
        
        if not documents:
            return 0
        
        # Update vector store
        self._update_vector_store(documents, rebuild=rebuild)
        
        return len(documents)
    
    def _load_from_config(self, config_path: str):
        """Load sources from JSON config file."""
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        for source in config.get('sources', []):
            source_type = source.get('type')
            
            if source_type == 'web':
                self.ingestor.add_web_source(source['url'], source.get('metadata'))
            elif source_type == 'local':
                self.ingestor.add_local_file(source['path'], source.get('metadata'))
            elif source_type == 'arxiv':
                self.ingestor.add_arxiv_source(
                    source['id'],
                    source.get('load_max_docs', 1),
                    source.get('metadata')
                )
            elif source_type == 's3':
                self.ingestor.add_s3_file(
                    source['bucket'],
                    source['key'],
                    metadata=source.get('metadata')
                )
    
    def _update_vector_store(self, documents: List[Document], rebuild: bool = False):
        """
        Update the vector store with new documents.
        Override this method to use your specific vector store.
        """
        # Example using FAISS
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_openai import OpenAIEmbeddings
            
            embeddings = OpenAIEmbeddings()
            
            if rebuild or not self.vector_store_path.exists():
                # Create new index
                vectorstore = FAISS.from_documents(documents, embeddings)
                vectorstore.save_local(str(self.vector_store_path))
            else:
                # Add to existing index
                vectorstore = FAISS.load_local(
                    str(self.vector_store_path),
                    embeddings,
                    allow_dangerous_deserialization=True
                )
                vectorstore.add_documents(documents)
                vectorstore.save_local(str(self.vector_store_path))
                
        except ImportError:
            # Fallback: save as JSON for later processing
            output_path = self.vector_store_path / "pending_documents.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'a') as f:
                for doc in documents:
                    f.write(json.dumps({
                        'content': doc.page_content,
                        'metadata': doc.metadata
                    }) + '\n')


def add_ingestion_commands(cli_group):
    """
    Add ingestion commands to your existing Click CLI.
    
    Usage in your cli.py:
        from ingest_integration import add_ingestion_commands
        
        @click.group()
        def cli():
            pass
        
        add_ingestion_commands(cli)
    """
    
    @cli_group.group()
    def ingest():
        """Document ingestion commands"""
        pass
    
    @ingest.command()
    @click.option('--url', multiple=True, help='Web URLs to ingest')
    @click.option('--file', multiple=True, type=click.Path(exists=True), help='Local files to ingest')
    @click.option('--arxiv', multiple=True, help='arXiv paper IDs to ingest')
    @click.option('--s3', multiple=True, help='S3 files (format: bucket/key)')
    @click.option('--config', type=click.Path(exists=True), help='JSON config file with sources')
    @click.option('--chunk-size', default=500, help='Chunk size for text splitting')
    @click.option('--rebuild', is_flag=True, help='Rebuild vector index from scratch')
    @click.option('--vectorstore', default='./vectorstore', help='Vector store path')
    def add(url, file, arxiv, s3, config, chunk_size, rebuild, vectorstore):
        """Add documents to the RAG system"""
        
        manager = RAGIngestionManager(
            vector_store_path=vectorstore,
            chunk_size=chunk_size
        )
        
        # Parse S3 paths
        s3_files = []
        for s3_path in s3:
            try:
                bucket, key = s3_path.split('/', 1)
                s3_files.append((bucket, key))
            except ValueError:
                click.echo(f"Warning: Invalid S3 path format: {s3_path}", err=True)
        
        # Show what we're ingesting
        total_sources = len(url) + len(file) + len(arxiv) + len(s3_files)
        if config:
            click.echo(f"Loading sources from: {config}")
        if total_sources > 0:
            click.echo(f"Ingesting {total_sources} source(s)...")
            if url:
                click.echo(f"  - {len(url)} web URL(s)")
            if file:
                click.echo(f"  - {len(file)} local file(s)")
            if arxiv:
                click.echo(f"  - {len(arxiv)} arXiv paper(s)")
            if s3_files:
                click.echo(f"  - {len(s3_files)} S3 object(s)")
        
        # Perform ingestion
        try:
            with click.progressbar(
                length=100,
                label='Processing documents'
            ) as bar:
                num_chunks = manager.ingest_and_index(
                    urls=url,
                    files=file,
                    arxiv_ids=arxiv,
                    s3_files=s3_files if s3_files else None,
                    config_file=config,
                    rebuild=rebuild
                )
                bar.update(100)
            
            click.echo(f"✓ Successfully processed {num_chunks} document chunks")
            click.echo(f"✓ Vector store updated: {vectorstore}")
            
        except Exception as e:
            click.echo(f"✗ Ingestion failed: {str(e)}", err=True)
            raise click.Abort()
    
    @ingest.command()
    @click.option('--vectorstore', default='./vectorstore', help='Vector store path')
    def status(vectorstore):
        """Show vector store status"""
        
        vectorstore_path = Path(vectorstore)
        
        if not vectorstore_path.exists():
            click.echo(f"✗ Vector store not found: {vectorstore}")
            return
        
        # Try to load and get stats
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_openai import OpenAIEmbeddings
            
            embeddings = OpenAIEmbeddings()
            vs = FAISS.load_local(
                str(vectorstore_path),
                embeddings,
                allow_dangerous_deserialization=True
            )
            
            click.echo(f"Vector Store: {vectorstore}")
            click.echo(f"Total documents: {vs.index.ntotal}")
            click.echo(f"Dimension: {vs.index.d}")
            
        except Exception as e:
            # Fallback: just show directory info
            files = list(vectorstore_path.glob('*'))
            click.echo(f"Vector Store: {vectorstore}")
            click.echo(f"Files: {len(files)}")
            for f in files:
                click.echo(f"  - {f.name} ({f.stat().st_size} bytes)")
    
    @ingest.command()
    @click.option('--vectorstore', default='./vectorstore', help='Vector store path')
    @click.confirmation_option(prompt='Are you sure you want to clear the vector store?')
    def clear(vectorstore):
        """Clear the vector store"""
        
        vectorstore_path = Path(vectorstore)
        
        if vectorstore_path.exists():
            import shutil
            shutil.rmtree(vectorstore_path)
            click.echo(f"✓ Vector store cleared: {vectorstore}")
        else:
            click.echo(f"Vector store does not exist: {vectorstore}")
    
    return cli_group


# Standalone usage example
if __name__ == '__main__':
    @click.group()
    def cli():
        """RAG Application"""
        pass
    
    # Add your existing commands here
    @cli.command()
    @click.argument('query')
    def query(query):
        """Query the RAG system"""
        click.echo(f"Querying: {query}")
        # Your query logic here
    
    # Add ingestion commands
    add_ingestion_commands(cli)
    
    cli()

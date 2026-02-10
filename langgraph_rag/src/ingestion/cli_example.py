# Example: Your existing RAG CLI with ingestion integrated
# src/rag_app/cli.py

import click
from pathlib import Path

# Your existing RAG imports
# from .retrieval import query_documents
# from .chat import start_chat_session

# Import the ingestion integration
from .ingest_integration import add_ingestion_commands


@click.group()
def cli():
    """RAG Application - Query, Chat, and Manage Documents"""
    pass


# ==========================================
# YOUR EXISTING RAG COMMANDS
# ==========================================

@cli.command()
@click.argument('query')
@click.option('--top-k', default=5, help='Number of results to return')
@click.option('--vectorstore', default='./vectorstore', help='Vector store path')
def query(query, top_k, vectorstore):
    """Query the RAG system"""
    click.echo(f"Querying: {query}")
    click.echo(f"Using vector store: {vectorstore}")
    
    # Your existing query logic
    # results = query_documents(query, top_k=top_k, vectorstore_path=vectorstore)
    # for i, result in enumerate(results, 1):
    #     click.echo(f"\n{i}. {result}")
    
    click.echo("(Query logic goes here)")


@cli.command()
@click.option('--vectorstore', default='./vectorstore', help='Vector store path')
@click.option('--model', default='gpt-4', help='LLM model to use')
def chat(vectorstore, model):
    """Start interactive chat session"""
    click.echo(f"Starting chat with {model}...")
    click.echo(f"Using vector store: {vectorstore}")
    
    # Your existing chat logic
    # start_chat_session(vectorstore_path=vectorstore, model=model)
    
    click.echo("(Chat session logic goes here)")


@cli.command()
@click.option('--vectorstore', default='./vectorstore', help='Vector store path')
def info(vectorstore):
    """Show RAG system information"""
    click.echo("=== RAG System Information ===")
    click.echo(f"Vector store: {vectorstore}")
    
    vectorstore_path = Path(vectorstore)
    if vectorstore_path.exists():
        click.echo("Status: ✓ Ready")
        
        # Show some stats
        files = list(vectorstore_path.glob('*'))
        total_size = sum(f.stat().st_size for f in files)
        click.echo(f"Files: {len(files)}")
        click.echo(f"Total size: {total_size / 1024 / 1024:.2f} MB")
    else:
        click.echo("Status: ✗ Not initialized")
        click.echo("Run 'rag ingest add --url <url>' to add documents")


# ==========================================
# ADD INGESTION COMMANDS
# ==========================================

# This adds the entire 'ingest' command group to your CLI
add_ingestion_commands(cli)


# ==========================================
# OPTIONAL: Direct shortcuts
# ==========================================

@cli.command()
@click.argument('urls', nargs=-1, required=True)
@click.option('--rebuild', is_flag=True, help='Rebuild vector index')
def add_urls(urls, rebuild):
    """Quick command to add web URLs (shortcut for 'ingest add')"""
    from .ingest_integration import RAGIngestionManager
    
    click.echo(f"Adding {len(urls)} URL(s)...")
    
    manager = RAGIngestionManager()
    num_chunks = manager.ingest_and_index(urls=list(urls), rebuild=rebuild)
    
    click.echo(f"✓ Added {num_chunks} chunks to vector store")


if __name__ == '__main__':
    cli()


# ==========================================
# USAGE EXAMPLES:
# ==========================================
"""
# Your existing commands still work:
python cli.py query "What is reward hacking?"
python cli.py chat
python cli.py info

# New ingestion commands:
python cli.py ingest add --url https://arxiv.org/abs/2103.00020
python cli.py ingest add --file research.pdf --arxiv 2103.00020
python cli.py ingest add --config sources.json --rebuild
python cli.py ingest status
python cli.py ingest clear

# Shortcut command:
python cli.py add-urls https://example.com/article1 https://example.com/article2
"""

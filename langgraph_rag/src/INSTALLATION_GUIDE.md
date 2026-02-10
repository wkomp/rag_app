# Ingestion Module - Complete Installation Guide

## 📁 Directory Structure

Place these files in your RAG application:

```
your-rag-app/
├── src/
│   ├── rag_app/
│   │   ├── __init__.py
│   │   ├── cli.py                    # Your existing RAG CLI
│   │   ├── ingest_integration.py     # NEW - Integration helper
│   │   ├── retrieval.py              # Your existing code
│   │   └── ...
│   │
│   └── ingestion/                     # NEW - Complete ingestion module
│       ├── __init__.py               # Package initialization
│       ├── __main__.py               # Makes module runnable
│       ├── ingest_app.py             # Core ingestion logic
│       ├── cli.py                    # Standalone CLI
│       ├── api.py                    # REST API server
│       ├── config.py                 # Configuration management
│       ├── utils.py                  # Helper utilities
│       ├── test_ingestion.py         # Unit tests
│       └── README.md                 # Module documentation
│
├── requirements.txt                   # Updated with dependencies
├── example_config.json               # Example configuration
├── .env.example                      # Environment variables template
└── README.md                         # Main project README
```

## 🚀 Installation Steps

### Step 1: Copy Files

Copy the `ingestion/` directory to your project:

```bash
# From where you downloaded the files
cp -r ingestion/ /path/to/your-rag-app/src/
```

### Step 2: Install Dependencies

```bash
cd your-rag-app
pip install -r requirements.txt
```

Core dependencies installed:
- `langchain` and `langchain-community` - Document processing
- `tiktoken` - Token counting
- `pypdf` - PDF support
- `beautifulsoup4` - Web scraping
- `flask` and `flask-cors` - API server
- `boto3` - AWS S3 support (optional)
- `google-*` packages - Google Drive support (optional)

### Step 3: Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env with your credentials
nano .env
```

Example `.env`:
```bash
# AWS (optional)
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_DEFAULT_REGION=us-east-1

# Google Drive (optional)
GOOGLE_DRIVE_CREDENTIALS=/path/to/credentials.json

# Defaults
DEFAULT_CHUNK_SIZE=500
DEFAULT_CHUNK_OVERLAP=50
```

### Step 4: Integrate with Your RAG CLI

Add to your `src/rag_app/cli.py`:

```python
from .ingest_integration import add_ingestion_commands

@click.group()
def cli():
    """Your RAG Application"""
    pass

# Your existing commands
@cli.command()
def query(query_text):
    # ... your code ...
    pass

# Add ingestion commands (ONE LINE!)
add_ingestion_commands(cli)

if __name__ == '__main__':
    cli()
```

### Step 5: Verify Installation

```bash
# Test the module directly
python -m ingestion --help

# Test via your RAG CLI
python -m rag_app.cli ingest --help

# Run tests
pytest src/ingestion/test_ingestion.py -v
```

## 📋 What Each File Does

### Core Files (Required)

**`__init__.py`**
- Makes `ingestion` a proper Python package
- Exports main classes for easy importing
- Version management

**`ingest_app.py`** ⭐ (Main file - 500+ lines)
- `DocumentIngestor` class - Core ingestion logic
- Support for all source types (web, local, S3, etc.)
- Smart text chunking with tiktoken
- Error handling and logging
- Backward-compatible `load_and_split()` function

**`__main__.py`**
- Makes module runnable as `python -m ingestion`
- Convenience wrapper for CLI

### Optional but Recommended

**`cli.py`**
- Standalone command-line interface
- Can be used independently of RAG app
- Full-featured with all options
- Progress bars and nice output

**`api.py`**
- REST API server (Flask)
- Useful for microservices architecture
- Endpoints for all ingestion operations
- CORS enabled for web frontends

**`config.py`**
- Centralized configuration management
- Reads from environment variables
- Validation helpers
- Easy to extend

**`utils.py`**
- Helper functions for common tasks
- Document deduplication
- Token estimation
- File handling utilities
- URL validation

**`test_ingestion.py`**
- Unit tests for core functionality
- Integration tests (require network)
- Run with pytest

**`README.md`**
- Documentation specific to ingestion module
- Quick reference for developers

## 🔗 Integration Patterns

### Pattern 1: Via Your RAG CLI (Recommended)

```python
# Your users run:
python -m rag_app.cli ingest add --url https://arxiv.org/abs/2103.00020
python -m rag_app.cli query "What is CLIP?"
```

### Pattern 2: As Python Library

```python
# In your RAG code
from ingestion import DocumentIngestor

def rebuild_index(urls):
    ingestor = DocumentIngestor()
    for url in urls:
        ingestor.add_web_source(url)
    
    documents = ingestor.ingest_all()
    # Add to your vector store
    update_vector_store(documents)
```

### Pattern 3: Standalone CLI

```python
# Users can also use ingestion directly
python -m ingestion.cli --web https://example.com --output docs.json
```

### Pattern 4: REST API Service

```bash
# Terminal 1: Start ingestion API
python -m ingestion.api

# Terminal 2: Your RAG app calls it
curl -X POST http://localhost:5000/ingest/batch \
  -d '{"sources": [{"type": "web", "url": "..."}]}'
```

## 🎯 Usage Examples

### Example 1: Simple Web Ingestion

```python
from ingestion import DocumentIngestor

ingestor = DocumentIngestor(chunk_size=500)
ingestor.add_web_source("https://lilianweng.github.io/posts/2024-11-28-reward-hacking/")
documents = ingestor.ingest_all()

print(f"Processed {len(documents)} chunks")
```

### Example 2: Multiple Sources

```python
from ingestion import DocumentIngestor

ingestor = DocumentIngestor()

# Web
ingestor.add_web_source("https://example.com/article")

# Local
ingestor.add_local_file("/path/to/research.pdf")

# arXiv
ingestor.add_arxiv_source("2103.00020")

# S3
ingestor.add_s3_file("my-bucket", "docs/paper.pdf")

# Process all at once
all_docs = ingestor.ingest_all()
```

### Example 3: Config File

Create `sources.json`:
```json
{
  "sources": [
    {"type": "web", "url": "https://example.com"},
    {"type": "arxiv", "id": "2103.00020"}
  ]
}
```

Use it:
```bash
python -m ingestion.cli --config sources.json --output result.json
```

### Example 4: Via RAG CLI

```bash
# Add documents
python -m rag_app.cli ingest add \
  --url https://example.com/article \
  --file research.pdf \
  --rebuild

# Check status
python -m rag_app.cli ingest status

# Query (your existing command)
python -m rag_app.cli query "What is reward hacking?"
```

## 🛠️ Customization

### Custom Vector Store

Edit `src/rag_app/ingest_integration.py`, method `_update_vector_store()`:

```python
def _update_vector_store(self, documents, rebuild=False):
    # Replace with your vector store
    from your_vectorstore import YourVectorStore
    
    vs = YourVectorStore()
    if rebuild:
        vs.create_index(documents)
    else:
        vs.add_documents(documents)
```

### Custom Document Loaders

Add to `ingestion/ingest_app.py`:

```python
def _load_custom_source(self, source: DocumentSource):
    """Add support for custom source type"""
    # Your custom logic here
    pass
```

### Custom Chunking Strategy

```python
from langchain.text_splitter import CharacterTextSplitter

# In DocumentIngestor.__init__
self.splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000,
    chunk_overlap=200
)
```

## 🧪 Testing

```bash
# Run all tests
pytest src/ingestion/test_ingestion.py -v

# Run only unit tests (no network required)
pytest src/ingestion/test_ingestion.py -v -m "not integration"

# Run integration tests (requires network)
pytest src/ingestion/test_ingestion.py -v -m integration

# With coverage
pytest src/ingestion/test_ingestion.py --cov=ingestion
```

## 🐛 Troubleshooting

### Import Error: No module named 'ingestion'

Make sure you're running from the project root:
```bash
cd your-rag-app
python -m rag_app.cli  # Not from src/
```

Or add to `PYTHONPATH`:
```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/your-rag-app/src"
```

### Google Drive Not Working

1. Install dependencies: `pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client`
2. Set up OAuth credentials in Google Cloud Console
3. Set environment variable: `GOOGLE_DRIVE_CREDENTIALS=/path/to/credentials.json`

### S3 Access Denied

1. Check AWS credentials: `aws s3 ls` (should work)
2. Verify bucket permissions
3. Use environment variables or pass credentials explicitly

### PDF Extraction Issues

Install system dependencies:
```bash
# Ubuntu/Debian
sudo apt-get install poppler-utils

# macOS
brew install poppler
```

## 📚 Additional Resources

- **Main README.md** - Complete project documentation
- **example_config.json** - Configuration examples
- **ingestion/README.md** - Module-specific docs
- **test_ingestion.py** - Usage examples in tests

## ✅ Checklist

- [ ] Copy `ingestion/` directory to `src/`
- [ ] Copy `ingest_integration.py` to `src/rag_app/`
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Set up `.env` file (if using S3/Google Drive)
- [ ] Add integration to your CLI
- [ ] Run tests: `pytest src/ingestion/test_ingestion.py`
- [ ] Test ingestion: `python -m rag_app.cli ingest add --url https://example.com`
- [ ] Customize vector store integration (in `ingest_integration.py`)

You're ready to go! 🚀

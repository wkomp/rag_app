# Ingestion Module - Quick Reference

## 📦 Files in ingestion/ Directory

### Required Files
```
ingestion/
├── __init__.py          # Package init - exports DocumentIngestor
├── __main__.py          # Makes module runnable
├── ingest_app.py        # CORE LOGIC - DocumentIngestor class
├── config.py            # Configuration management
└── utils.py             # Helper functions
```

### Optional Files
```
├── cli.py               # Standalone CLI tool
├── api.py               # REST API server
├── test_ingestion.py    # Unit tests
└── README.md            # Module documentation
```

## 🚀 Quick Start (3 Commands)

```bash
# 1. Copy to your project
cp -r ingestion/ /path/to/your-rag-app/src/

# 2. Install dependencies
pip install -r requirements.txt

# 3. Test it
python -m ingestion --help
```

## 💻 Common Usage Patterns

### Pattern 1: Import as Library
```python
from ingestion import DocumentIngestor

ingestor = DocumentIngestor(chunk_size=500)
ingestor.add_web_source("https://example.com")
docs = ingestor.ingest_all()
```

### Pattern 2: Use via RAG CLI
```bash
# In your src/rag_app/cli.py, add:
from .ingest_integration import add_ingestion_commands
add_ingestion_commands(cli)

# Then use:
python -m rag_app.cli ingest add --url https://example.com
```

### Pattern 3: Standalone CLI
```bash
python -m ingestion.cli --web https://example.com --output data.json
```

### Pattern 4: REST API
```bash
python -m ingestion.api  # Start server on port 5000
```

## 📝 Essential Code Snippets

### Basic Ingestion
```python
from ingestion import DocumentIngestor

ingestor = DocumentIngestor()
ingestor.add_web_source("https://example.com/article")
ingestor.add_local_file("/path/to/file.pdf")
ingestor.add_arxiv_source("2103.00020")

documents = ingestor.ingest_all()
print(f"Got {len(documents)} chunks")
```

### With Config File
```python
from ingestion import DocumentIngestor
import json

with open('config.json') as f:
    config = json.load(f)

ingestor = DocumentIngestor()
for source in config['sources']:
    if source['type'] == 'web':
        ingestor.add_web_source(source['url'])
    elif source['type'] == 'arxiv':
        ingestor.add_arxiv_source(source['id'])

docs = ingestor.ingest_all()
```

### Add to Vector Store
```python
from ingestion import DocumentIngestor
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Ingest
ingestor = DocumentIngestor()
ingestor.add_web_source("https://example.com")
documents = ingestor.ingest_all()

# Store
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents, embeddings)
vectorstore.save_local("./vectorstore")
```

## 🎯 Source Types Reference

```python
# Web URLs
ingestor.add_web_source("https://example.com")

# Local Files
ingestor.add_local_file("/path/to/file.pdf")

# Directories
ingestor.add_directory("/path/to/docs", glob_pattern="**/*.pdf")

# arXiv Papers
ingestor.add_arxiv_source("2103.00020")

# AWS S3
ingestor.add_s3_file("bucket-name", "path/to/file.pdf")

# Google Drive
ingestor.add_google_drive_file("file-id", "/path/to/credentials.json")
```

## 🔧 Configuration Options

### Via Code
```python
DocumentIngestor(
    chunk_size=500,          # Max chunk size
    chunk_overlap=50,        # Overlap between chunks
    encoding_name="cl100k_base"  # Tokenizer
)
```

### Via Environment (.env)
```bash
DEFAULT_CHUNK_SIZE=500
DEFAULT_CHUNK_OVERLAP=50
AWS_ACCESS_KEY_ID=your_key
GOOGLE_DRIVE_CREDENTIALS=/path/to/creds.json
```

## 📊 CLI Commands Reference

### Standalone CLI
```bash
# Basic usage
python -m ingestion.cli --web URL --output file.json

# Multiple sources
python -m ingestion.cli \
  --web https://example.com \
  --local file.pdf \
  --arxiv 2103.00020

# With config
python -m ingestion.cli --config sources.json --output result.json

# Options
--chunk-size 500        # Chunk size
--chunk-overlap 50      # Overlap
--verbose              # Detailed logging
```

### Integrated with RAG CLI
```bash
# After adding to your CLI:
python -m rag_app.cli ingest add --url URL
python -m rag_app.cli ingest add --file PATH
python -m rag_app.cli ingest add --config CONFIG_FILE
python -m rag_app.cli ingest status
python -m rag_app.cli ingest clear
```

## 🌐 API Endpoints

```bash
# Start server
python -m ingestion.api

# Endpoints
GET  /health                 # Health check
GET  /sources/summary        # Get sources summary
POST /sources/clear          # Clear sources
POST /sources/web            # Add web source
POST /sources/local          # Add local file
POST /sources/arxiv          # Add arXiv paper
POST /sources/s3             # Add S3 file
POST /ingest                 # Trigger ingestion
POST /ingest/batch           # Batch process
```

Example API call:
```bash
curl -X POST http://localhost:5000/sources/web \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com"}'
```

## 🧪 Testing

```bash
# All tests
pytest src/ingestion/test_ingestion.py -v

# Unit tests only (no network)
pytest src/ingestion/test_ingestion.py -v -m "not integration"

# Integration tests (needs network)
pytest src/ingestion/test_ingestion.py -v -m integration
```

## 🔍 Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'ingestion'` | Run from project root, not from `src/` |
| Google Drive not working | Install: `pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client` |
| S3 access denied | Check AWS credentials with `aws s3 ls` |
| PDF errors | Install: `brew install poppler` (Mac) or `apt-get install poppler-utils` (Linux) |
| Import errors | Run: `pip install -r requirements.txt` |

## 📂 File Descriptions

| File | Lines | Purpose |
|------|-------|---------|
| `ingest_app.py` | 500+ | Core logic - DocumentIngestor class |
| `cli.py` | 200+ | Command-line interface |
| `api.py` | 300+ | REST API server |
| `config.py` | 80 | Configuration management |
| `utils.py` | 200+ | Helper utilities |
| `test_ingestion.py` | 200+ | Unit & integration tests |
| `__init__.py` | 30 | Package exports |
| `__main__.py` | 10 | Makes module runnable |

## 🎨 Customization Points

### Custom Chunking
```python
# In ingest_app.py, modify DocumentIngestor.__init__
from langchain.text_splitter import CharacterTextSplitter

self.splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=1000
)
```

### Custom Loader
```python
# In ingest_app.py, add new method
def _load_custom_source(self, source):
    # Your custom loader logic
    pass
```

### Custom Vector Store
```python
# In rag_integration.py, modify _update_vector_store
def _update_vector_store(self, documents, rebuild=False):
    from your_package import YourVectorStore
    vs = YourVectorStore()
    vs.add(documents)
```

## 📚 Import Examples

```python
# Import main class
from ingestion import DocumentIngestor

# Import enums
from ingestion import SourceType

# Import backward-compatible function
from ingestion import load_and_split

# Import utilities
from ingestion.utils import estimate_tokens, deduplicate_documents

# Import config
from ingestion.config import config
```

## ✅ Integration Checklist

- [ ] Copy `ingestion/` to `src/`
- [ ] Copy `ingest_integration.py` to `src/rag_app/`
- [ ] Run `pip install -r requirements.txt`
- [ ] Add integration to your CLI (2 lines of code)
- [ ] Create `.env` file (optional, for S3/GDrive)
- [ ] Test: `python -m ingestion --help`
- [ ] Test: `python -m rag_app.cli ingest --help`
- [ ] Customize vector store in `ingest_integration.py`

Done! Your RAG app now has enterprise-grade document ingestion. 🎉

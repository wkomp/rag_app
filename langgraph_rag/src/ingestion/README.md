# RAG Document Ingestion App

A robust, production-ready document ingestion system for RAG (Retrieval-Augmented Generation) applications. Supports multiple document sources including web URLs, local files, Google Drive, S3, and arXiv.

## Features

- 🌐 **Multi-source Support**: Web URLs, local files, directories, Google Drive, S3, arXiv
- 🔧 **Flexible Configuration**: JSON config files or programmatic API
- 📝 **Smart Chunking**: Configurable text splitting with token-aware chunking
- 🎯 **Metadata Tracking**: Preserve source information and custom metadata
- 🚀 **Multiple Interfaces**: Python API, CLI, and REST API
- 📊 **Production Ready**: Comprehensive error handling and logging

## Installation

```bash
# Clone or copy the files to your project
pip install -r requirements.txt
```

### Optional Dependencies

For Google Drive support:
```bash
pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client
```

For S3 support:
```bash
pip install boto3
```

## Quick Start

### Python API

```python
from ingest_app import DocumentIngestor

# Initialize
ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)

# Add sources
ingestor.add_web_source("https://example.com/article")
ingestor.add_local_file("/path/to/document.pdf")
ingestor.add_arxiv_source("2103.00020")

# Ingest and process
documents = ingestor.ingest_all()

print(f"Processed {len(documents)} chunks")
```

### Command Line Interface

```bash
# Ingest from web URLs
python cli.py --web https://example.com/article1 https://example.com/article2

# Ingest from local files
python cli.py --local document1.pdf document2.txt

# Ingest from directory
python cli.py --directory /path/to/docs --glob "**/*.pdf"

# Ingest from arXiv
python cli.py --arxiv 2103.00020 1706.03762

# Combine multiple sources
python cli.py \
  --web https://example.com/article \
  --local document.pdf \
  --arxiv 2103.00020 \
  --output output.json

# Use config file
python cli.py --config example_config.json --output output.json
```

### REST API

Start the server:
```bash
python api.py
```

Add sources via HTTP:
```bash
# Add web source
curl -X POST http://localhost:5000/sources/web \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com/article"}'

# Add arXiv source
curl -X POST http://localhost:5000/sources/arxiv \
  -H "Content-Type: application/json" \
  -d '{"arxiv_id": "2103.00020"}'

# Trigger ingestion
curl -X POST http://localhost:5000/ingest

# Batch processing
curl -X POST http://localhost:5000/ingest/batch \
  -H "Content-Type: application/json" \
  -d '{
    "sources": [
      {"type": "web", "url": "https://example.com/article"},
      {"type": "arxiv", "arxiv_id": "2103.00020"}
    ],
    "chunk_size": 500
  }'
```

## Configuration

### JSON Configuration File

Create a `config.json` file:

```json
{
  "chunk_size": 500,
  "chunk_overlap": 50,
  "sources": [
    {
      "type": "web",
      "url": "https://example.com/article",
      "metadata": {
        "category": "Research",
        "importance": "high"
      }
    },
    {
      "type": "local",
      "path": "/path/to/document.pdf",
      "metadata": {
        "author": "John Doe"
      }
    },
    {
      "type": "arxiv",
      "id": "2103.00020",
      "load_max_docs": 1
    },
    {
      "type": "directory",
      "path": "/path/to/documents",
      "glob": "**/*.pdf"
    },
    {
      "type": "s3",
      "bucket": "my-bucket",
      "key": "documents/research.pdf",
      "region_name": "us-east-1"
    },
    {
      "type": "google_drive",
      "file_id": "1234567890abcdef",
      "credentials_path": "/path/to/credentials.json"
    }
  ]
}
```

Then use it:
```bash
python cli.py --config config.json
```

## Source Types

### 1. Web URLs

```python
ingestor.add_web_source(
    url="https://example.com/article",
    metadata={"category": "blog"}
)
```

### 2. Local Files

Supports: PDF, TXT, DOCX, HTML, Markdown, and more

```python
ingestor.add_local_file(
    file_path="/path/to/document.pdf",
    metadata={"author": "Jane Doe"}
)
```

### 3. Directories

Recursively process all files in a directory:

```python
ingestor.add_directory(
    directory_path="/path/to/documents",
    glob_pattern="**/*.pdf",  # Only PDFs
    metadata={"source": "internal"}
)
```

### 4. Google Drive

Requires Google Cloud credentials:

```python
ingestor.add_google_drive_file(
    file_id="1234567890abcdef",
    credentials_path="/path/to/credentials.json",
    metadata={"shared": True}
)
```

**Setting up Google Drive:**
1. Create a project in Google Cloud Console
2. Enable Google Drive API
3. Create OAuth 2.0 credentials
4. Download credentials JSON

### 5. AWS S3

```python
ingestor.add_s3_file(
    bucket="my-bucket",
    key="documents/research.pdf",
    aws_access_key_id="YOUR_KEY",  # Optional if using AWS CLI config
    aws_secret_access_key="YOUR_SECRET",  # Optional
    region_name="us-east-1",
    metadata={"cloud": "aws"}
)
```

### 6. arXiv

Download and process academic papers:

```python
ingestor.add_arxiv_source(
    arxiv_id="2103.00020",  # CLIP paper
    load_max_docs=1,
    metadata={"topic": "multimodal"}
)
```

## Advanced Usage

### Custom Chunking Strategies

```python
# Larger chunks for dense technical content
ingestor = DocumentIngestor(
    chunk_size=1000,
    chunk_overlap=100,
    encoding_name="cl100k_base"  # GPT-4/Claude tokenizer
)

# Smaller chunks for conversational content
ingestor = DocumentIngestor(
    chunk_size=300,
    chunk_overlap=30
)
```

### Batch Processing

```python
# Process multiple sources efficiently
sources = [
    ("web", "https://example.com/1"),
    ("web", "https://example.com/2"),
    ("local", "/path/to/file.pdf"),
]

for source_type, location in sources:
    if source_type == "web":
        ingestor.add_web_source(location)
    elif source_type == "local":
        ingestor.add_local_file(location)

documents = ingestor.ingest_all()
```

### Filtering and Processing

```python
documents = ingestor.ingest_all()

# Filter by source type
web_docs = [d for d in documents if d.metadata.get("source_type") == "web"]

# Filter by custom metadata
research_docs = [d for d in documents if d.metadata.get("category") == "research"]

# Get statistics
total_chars = sum(len(d.page_content) for d in documents)
avg_chunk_size = total_chars / len(documents)
```

### Error Handling

```python
import logging

# Enable detailed logging
logging.basicConfig(level=logging.DEBUG)

# Graceful error handling
try:
    ingestor.add_local_file("/nonexistent/file.pdf")
except FileNotFoundError as e:
    print(f"File not found: {e}")

# Continue on errors - failed sources are logged but don't stop processing
documents = ingestor.ingest_all()  # Returns documents from successful sources
```

## Integration with Vector Stores

### FAISS

```python
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

# Ingest documents
ingestor = DocumentIngestor()
ingestor.add_web_source("https://example.com/article")
documents = ingestor.ingest_all()

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(documents, embeddings)

# Save for later use
vectorstore.save_local("vectorstore")
```

### ChromaDB

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

documents = ingestor.ingest_all()

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_db"
)
```

## Environment Variables

Create a `.env` file:

```bash
# AWS credentials (if not using AWS CLI config)
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_DEFAULT_REGION=us-east-1

# Google Drive credentials path
GOOGLE_DRIVE_CREDENTIALS=/path/to/credentials.json

# Chunking defaults
DEFAULT_CHUNK_SIZE=500
DEFAULT_CHUNK_OVERLAP=50
```

## CLI Reference

```bash
python cli.py [OPTIONS]

Options:
  --chunk-size INT          Maximum chunk size (default: 500)
  --chunk-overlap INT       Chunk overlap (default: 50)
  --output PATH            Output file path
  --output-format FORMAT   json or txt (default: json)
  --config PATH            JSON config file
  --verbose                Enable verbose logging
  
  --web URL [URL ...]      Web URLs to ingest
  --local PATH [PATH ...]  Local files to ingest
  --directory PATH         Directory to ingest
  --glob PATTERN           Glob pattern (default: **/*) 
  --arxiv ID [ID ...]      arXiv paper IDs
  --s3 BUCKET/KEY [...]    S3 objects (format: bucket/key)
  --gdrive ID [ID ...]     Google Drive file IDs
  --gdrive-credentials PATH Google Drive credentials
```

## REST API Reference

### Endpoints

- `GET /health` - Health check
- `GET /sources/summary` - Get sources summary
- `POST /sources/clear` - Clear all sources
- `POST /sources/web` - Add web source
- `POST /sources/local` - Add local file
- `POST /sources/directory` - Add directory
- `POST /sources/arxiv` - Add arXiv source
- `POST /sources/s3` - Add S3 source
- `POST /sources/gdrive` - Add Google Drive source
- `POST /ingest` - Trigger ingestion
- `POST /ingest/batch` - Batch add and ingest

See `api.py` for detailed request/response formats.

## Best Practices

1. **Start with smaller chunks** (300-500) for better retrieval precision
2. **Use metadata** extensively to enable filtering and source tracking
3. **Test with a few sources first** before scaling up
4. **Monitor memory usage** when processing large document sets
5. **Use batch processing** for large numbers of similar sources
6. **Enable logging** in production to track issues
7. **Store vector embeddings** separately for reuse

## Troubleshooting

### Common Issues

**ImportError for Google Drive:**
```bash
pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client
```

**ImportError for S3:**
```bash
pip install boto3
```

**Unstructured parsing errors:**
```bash
# Install system dependencies (Ubuntu/Debian)
sudo apt-get install -y libmagic-dev poppler-utils tesseract-ocr

# macOS
brew install libmagic poppler tesseract
```

**Rate limiting on web scraping:**
Add delays between requests or use a proxy service.

## License

MIT License - feel free to use in your projects!

## Contributing

Contributions welcome! Areas for improvement:
- Additional document loaders (Notion, Confluence, etc.)
- Async processing for better performance
- Progress tracking UI
- Document deduplication
- Incremental updates

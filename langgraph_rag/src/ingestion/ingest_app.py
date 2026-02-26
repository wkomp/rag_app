# src/rag_app/ingest_app.py
"""
Robust document ingestion system for RAG applications.
Supports: Web URLs, Local files, Google Drive, S3, and arXiv.
"""

import os
from typing import List, Dict, Optional, Union, TYPE_CHECKING
from pathlib import Path
from dataclasses import dataclass
from enum import Enum
import logging

# LAZY IMPORTS - Don't import heavy langchain modules until actually needed
# This prevents the script from hanging on startup
if TYPE_CHECKING:
    from langchain_community.document_loaders import (
        WebBaseLoader,
        PyPDFLoader,
        UnstructuredFileLoader,
        DirectoryLoader,
        ArxivLoader,
        GoogleDriveLoader,
        S3FileLoader,
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain.schema import Document

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SourceType(Enum):
    """Enumeration of supported document sources."""
    WEB = "web"
    LOCAL = "local"
    DIRECTORY = "directory"
    GOOGLE_DRIVE = "google_drive"
    S3 = "s3"
    ARXIV = "arxiv"


@dataclass
class DocumentSource:
    """Configuration for a document source."""
    source_type: SourceType
    location: str  # URL, file path, or identifier
    metadata: Optional[Dict] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class DocumentIngestor:
    """
    Main class for ingesting documents from multiple sources.
    
    Example usage:
        ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
        
        # Add sources
        ingestor.add_web_source("https://example.com/article")
        ingestor.add_local_file("/path/to/document.pdf")
        ingestor.add_arxiv_source("2103.00020")
        
        # Ingest all
        documents = ingestor.ingest_all()
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base"
    ):
        """
        Initialize the document ingestor.
        
        Args:
            chunk_size: Maximum size of text chunks
            chunk_overlap: Overlap between consecutive chunks
            encoding_name: Tokenizer encoding to use (default for GPT-4/Claude)
        """
        self.sources: List[DocumentSource] = []
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding_name = encoding_name
        
        # Lazy initialize text splitter (only when needed)
        self._splitter = None
    
    @property
    def splitter(self):
        """Lazy-load text splitter only when actually needed."""
        if self._splitter is None:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            self._splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                encoding_name=self.encoding_name,
            )
        return self._splitter
        
    def add_source(self, source: DocumentSource):
        """Add a document source to the ingestion queue."""
        self.sources.append(source)
        logger.info(f"Added {source.source_type.value} source: {source.location}")
        
    def add_web_source(self, url: str, metadata: Optional[Dict] = None):
        """Add a web URL to ingest."""
        source = DocumentSource(
            source_type=SourceType.WEB,
            location=url,
            metadata=metadata or {}
        )
        self.add_source(source)
        
    def add_local_file(self, file_path: str, metadata: Optional[Dict] = None):
        """Add a local file to ingest."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        source = DocumentSource(
            source_type=SourceType.LOCAL,
            location=file_path,
            metadata=metadata or {}
        )
        self.add_source(source)
        
    def add_directory(
        self, 
        directory_path: str, 
        glob_pattern: str = "**/*",
        metadata: Optional[Dict] = None
    ):
        """Add all files in a directory to ingest."""
        if not os.path.isdir(directory_path):
            raise NotADirectoryError(f"Directory not found: {directory_path}")
        
        source = DocumentSource(
            source_type=SourceType.DIRECTORY,
            location=directory_path,
            metadata={**(metadata or {}), "glob_pattern": glob_pattern}
        )
        self.add_source(source)
        
    def add_google_drive_file(
        self, 
        file_id: str, 
        credentials_path: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """Add a Google Drive file to ingest."""
        source = DocumentSource(
            source_type=SourceType.GOOGLE_DRIVE,
            location=file_id,
            metadata={
                **(metadata or {}),
                "credentials_path": credentials_path
            }
        )
        self.add_source(source)
        
    def add_s3_file(
        self,
        bucket: str,
        key: str,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        region_name: Optional[str] = None,
        metadata: Optional[Dict] = None
    ):
        """Add an S3 object to ingest."""
        source = DocumentSource(
            source_type=SourceType.S3,
            location=f"s3://{bucket}/{key}",
            metadata={
                **(metadata or {}),
                "bucket": bucket,
                "key": key,
                "aws_access_key_id": aws_access_key_id,
                "aws_secret_access_key": aws_secret_access_key,
                "region_name": region_name
            }
        )
        self.add_source(source)
        
    def add_arxiv_source(
        self,
        arxiv_id: str,
        load_max_docs: int = 1,
        metadata: Optional[Dict] = None
    ):
        """Add an arXiv paper to ingest."""
        source = DocumentSource(
            source_type=SourceType.ARXIV,
            location=arxiv_id,
            metadata={
                **(metadata or {}),
                "load_max_docs": load_max_docs
            }
        )
        self.add_source(source)
        
    def _load_web_documents(self, source: DocumentSource) -> List["Document"]:
        """Load documents from a web URL."""
        try:
            from langchain_community.document_loaders import WebBaseLoader
            
            loader = WebBaseLoader(source.location)
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "web"
            return docs
        except Exception as e:
            logger.error(f"Error loading web source {source.location}: {e}")
            return []
            return []
            
    def _load_local_documents(self, source: DocumentSource) -> List["Document"]:
        """Load documents from a local file."""
        try:
            from langchain_community.document_loaders import PyPDFLoader, UnstructuredFileLoader
            
            file_path = source.location
            file_extension = Path(file_path).suffix.lower()
            
            # Choose loader based on file type
            if file_extension == '.pdf':
                loader = PyPDFLoader(file_path)
            else:
                # UnstructuredFileLoader handles many formats
                loader = UnstructuredFileLoader(file_path)
                
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "local"
                doc.metadata["file_path"] = file_path
            return docs
        except Exception as e:
            logger.error(f"Error loading local file {source.location}: {e}")
            return []
            
    def _load_directory_documents(self, source: DocumentSource) -> List["Document"]:
        """Load all documents from a directory."""
        try:
            from langchain_community.document_loaders import DirectoryLoader
            
            glob_pattern = source.metadata.get("glob_pattern", "**/*")
            loader = DirectoryLoader(
                source.location,
                glob=glob_pattern,
                show_progress=True
            )
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "directory"
            return docs
        except Exception as e:
            logger.error(f"Error loading directory {source.location}: {e}")
            return []
            
    def _load_google_drive_documents(self, source: DocumentSource) -> List["Document"]:
        """Load documents from Google Drive."""
        try:
            from langchain_community.document_loaders import GoogleDriveLoader
            
            credentials_path = source.metadata.get("credentials_path")
            loader = GoogleDriveLoader(
                file_ids=[source.location],
                credentials_path=credentials_path,
            )
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "google_drive"
            return docs
        except ImportError:
            logger.error("Google Drive support requires: pip install google-auth-oauthlib google-auth-httplib2 google-api-python-client")
            return []
        except Exception as e:
            logger.error(f"Error loading Google Drive file {source.location}: {e}")
            return []
            
    def _load_s3_documents(self, source: DocumentSource) -> List["Document"]:
        """Load documents from S3."""
        try:
            from langchain_community.document_loaders import S3FileLoader
            import boto3
            
            bucket = source.metadata["bucket"]
            key = source.metadata["key"]
            
            # Create S3 client with credentials if provided
            s3_kwargs = {}
            if source.metadata.get("aws_access_key_id"):
                s3_kwargs["aws_access_key_id"] = source.metadata["aws_access_key_id"]
            if source.metadata.get("aws_secret_access_key"):
                s3_kwargs["aws_secret_access_key"] = source.metadata["aws_secret_access_key"]
            if source.metadata.get("region_name"):
                s3_kwargs["region_name"] = source.metadata["region_name"]
                
            loader = S3FileLoader(bucket, key)
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "s3"
            return docs
        except ImportError:
            logger.error("S3 support requires: pip install boto3")
            return []
        except Exception as e:
            logger.error(f"Error loading S3 file {source.location}: {e}")
            return []
            
    def _load_arxiv_documents(self, source: DocumentSource) -> List["Document"]:
        """Load documents from arXiv."""
        try:
            from langchain_community.document_loaders import ArxivLoader
            
            load_max_docs = source.metadata.get("load_max_docs", 1)
            loader = ArxivLoader(
                query=source.location,
                load_max_docs=load_max_docs
            )
            docs = loader.load()
            for doc in docs:
                doc.metadata.update(source.metadata)
                doc.metadata["source_type"] = "arxiv"
            return docs
        except Exception as e:
            logger.error(f"Error loading arXiv paper {source.location}: {e}")
            return []
            
    def load_documents(self) -> List["Document"]:
        """Load all documents from configured sources."""
        all_docs = []
        
        for source in self.sources:
            logger.info(f"Loading {source.source_type.value} source: {source.location}")
            
            if source.source_type == SourceType.WEB:
                docs = self._load_web_documents(source)
            elif source.source_type == SourceType.LOCAL:
                docs = self._load_local_documents(source)
            elif source.source_type == SourceType.DIRECTORY:
                docs = self._load_directory_documents(source)
            elif source.source_type == SourceType.GOOGLE_DRIVE:
                docs = self._load_google_drive_documents(source)
            elif source.source_type == SourceType.S3:
                docs = self._load_s3_documents(source)
            elif source.source_type == SourceType.ARXIV:
                docs = self._load_arxiv_documents(source)
            else:
                logger.warning(f"Unknown source type: {source.source_type}")
                continue
                
            all_docs.extend(docs)
            logger.info(f"Loaded {len(docs)} documents from {source.location}")
            
        logger.info(f"Total documents loaded: {len(all_docs)}")
        return all_docs
        
    def ingest_all(self) -> List["Document"]:
        """Load and split all documents."""
        docs = self.load_documents()
        
        if not docs:
            logger.warning("No documents loaded")
            return []
            
        logger.info("Splitting documents into chunks...")
        split_docs = self.splitter.split_documents(docs)
        logger.info(f"Created {len(split_docs)} chunks from {len(docs)} documents")
        
        return split_docs
        
    def clear_sources(self):
        """Clear all configured sources."""
        self.sources = []
        logger.info("Cleared all sources")
        
    def get_sources_summary(self) -> Dict:
        """Get a summary of configured sources."""
        summary = {source_type.value: 0 for source_type in SourceType}
        for source in self.sources:
            summary[source.source_type.value] += 1
        return summary


# Backward compatible function for existing code
def load_and_split(urls: List[str] = None, chunk_size: int = 500, chunk_overlap: int = 50) -> List["Document"]:
    """
    Legacy function for backward compatibility.
    
    Args:
        urls: List of URLs to load
        chunk_size: Maximum size of text chunks
        chunk_overlap: Overlap between chunks
    
    Returns:
        List of split document chunks
    """
    if urls is None:
        urls = [
            "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
            "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
        ]
    
    ingestor = DocumentIngestor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    for url in urls:
        ingestor.add_web_source(url)
    
    return ingestor.ingest_all()
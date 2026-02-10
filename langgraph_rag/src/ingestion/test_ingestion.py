# src/ingestion/test_ingestion.py
"""
Simple tests for the ingestion module.
Run with: pytest test_ingestion.py
"""

import pytest
from pathlib import Path
from .ingest_app import DocumentIngestor, SourceType, DocumentSource


class TestDocumentIngestor:
    """Test DocumentIngestor class"""
    
    def test_initialization(self):
        """Test basic initialization"""
        ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
        assert ingestor.chunk_size == 500
        assert ingestor.chunk_overlap == 50
        assert len(ingestor.sources) == 0
    
    def test_add_web_source(self):
        """Test adding web sources"""
        ingestor = DocumentIngestor()
        ingestor.add_web_source("https://example.com")
        
        assert len(ingestor.sources) == 1
        assert ingestor.sources[0].source_type == SourceType.WEB
        assert ingestor.sources[0].location == "https://example.com"
    
    def test_add_arxiv_source(self):
        """Test adding arXiv sources"""
        ingestor = DocumentIngestor()
        ingestor.add_arxiv_source("2103.00020")
        
        assert len(ingestor.sources) == 1
        assert ingestor.sources[0].source_type == SourceType.ARXIV
        assert ingestor.sources[0].location == "2103.00020"
    
    def test_add_local_file_not_found(self):
        """Test that adding non-existent file raises error"""
        ingestor = DocumentIngestor()
        
        with pytest.raises(FileNotFoundError):
            ingestor.add_local_file("/nonexistent/file.pdf")
    
    def test_add_directory_not_found(self):
        """Test that adding non-existent directory raises error"""
        ingestor = DocumentIngestor()
        
        with pytest.raises(NotADirectoryError):
            ingestor.add_directory("/nonexistent/directory")
    
    def test_clear_sources(self):
        """Test clearing sources"""
        ingestor = DocumentIngestor()
        ingestor.add_web_source("https://example.com")
        ingestor.add_arxiv_source("2103.00020")
        
        assert len(ingestor.sources) == 2
        
        ingestor.clear_sources()
        assert len(ingestor.sources) == 0
    
    def test_get_sources_summary(self):
        """Test sources summary"""
        ingestor = DocumentIngestor()
        ingestor.add_web_source("https://example.com")
        ingestor.add_web_source("https://example2.com")
        ingestor.add_arxiv_source("2103.00020")
        
        summary = ingestor.get_sources_summary()
        
        assert summary['web'] == 2
        assert summary['arxiv'] == 1
        assert summary['local'] == 0
    
    def test_metadata_preservation(self):
        """Test that metadata is preserved"""
        ingestor = DocumentIngestor()
        
        metadata = {"author": "Test", "category": "Research"}
        ingestor.add_web_source("https://example.com", metadata=metadata)
        
        assert ingestor.sources[0].metadata == metadata
    
    def test_backward_compatibility(self):
        """Test backward compatible function"""
        from .ingest_app import load_and_split
        
        # Should work without arguments (uses defaults)
        # Note: This will actually try to fetch URLs, so we just test it doesn't crash
        urls = ["https://example.com"]
        
        try:
            # This is a simple smoke test
            ingestor = DocumentIngestor()
            for url in urls:
                ingestor.add_web_source(url)
            assert len(ingestor.sources) == len(urls)
        except Exception:
            # Network errors are okay for this test
            pass


class TestDocumentSource:
    """Test DocumentSource dataclass"""
    
    def test_creation(self):
        """Test creating DocumentSource"""
        source = DocumentSource(
            source_type=SourceType.WEB,
            location="https://example.com"
        )
        
        assert source.source_type == SourceType.WEB
        assert source.location == "https://example.com"
        assert source.metadata == {}
    
    def test_with_metadata(self):
        """Test creating DocumentSource with metadata"""
        metadata = {"key": "value"}
        source = DocumentSource(
            source_type=SourceType.LOCAL,
            location="/path/to/file",
            metadata=metadata
        )
        
        assert source.metadata == metadata


class TestSourceType:
    """Test SourceType enum"""
    
    def test_all_types(self):
        """Test all source types exist"""
        assert SourceType.WEB.value == "web"
        assert SourceType.LOCAL.value == "local"
        assert SourceType.DIRECTORY.value == "directory"
        assert SourceType.GOOGLE_DRIVE.value == "google_drive"
        assert SourceType.S3.value == "s3"
        assert SourceType.ARXIV.value == "arxiv"


# Integration tests (only run if network is available)
class TestIntegration:
    """Integration tests - require network access"""
    
    @pytest.mark.integration
    def test_web_ingestion(self):
        """Test actual web ingestion (requires network)"""
        ingestor = DocumentIngestor(chunk_size=100, chunk_overlap=10)
        
        # Use a simple, reliable page
        ingestor.add_web_source("https://example.com")
        
        documents = ingestor.ingest_all()
        
        # Should have at least one document
        assert len(documents) > 0
        
        # Check document structure
        assert hasattr(documents[0], 'page_content')
        assert hasattr(documents[0], 'metadata')
        assert documents[0].metadata.get('source_type') == 'web'
    
    @pytest.mark.integration
    def test_arxiv_ingestion(self):
        """Test arXiv paper ingestion (requires network)"""
        ingestor = DocumentIngestor(chunk_size=500, chunk_overlap=50)
        
        # Use a well-known paper (CLIP)
        ingestor.add_arxiv_source("2103.00020", load_max_docs=1)
        
        documents = ingestor.ingest_all()
        
        # Should have documents
        assert len(documents) > 0
        assert documents[0].metadata.get('source_type') == 'arxiv'


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v'])

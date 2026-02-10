# src/ingestion/utils.py
"""
Utility functions for the ingestion module.
"""

import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime


def generate_document_id(content: str, metadata: dict = None) -> str:
    """
    Generate a unique ID for a document based on its content.
    
    Args:
        content: Document content
        metadata: Optional metadata to include in hash
        
    Returns:
        Hexadecimal hash string
    """
    hash_input = content
    if metadata:
        hash_input += json.dumps(metadata, sort_keys=True)
    
    return hashlib.sha256(hash_input.encode()).hexdigest()[:16]


def estimate_tokens(text: str, encoding_name: str = 'cl100k_base') -> int:
    """
    Estimate the number of tokens in a text string.
    
    Args:
        text: Text to count tokens for
        encoding_name: Tokenizer encoding name
        
    Returns:
        Estimated token count
    """
    try:
        import tiktoken
        encoding = tiktoken.get_encoding(encoding_name)
        return len(encoding.encode(text))
    except ImportError:
        # Fallback: rough estimate (1 token ≈ 4 characters)
        return len(text) // 4


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename for safe storage.
    
    Args:
        filename: Original filename
        
    Returns:
        Sanitized filename
    """
    # Remove or replace problematic characters
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    
    # Limit length
    max_length = 255
    if len(filename) > max_length:
        name, ext = Path(filename).stem, Path(filename).suffix
        name = name[:max_length - len(ext) - 1]
        filename = f"{name}{ext}"
    
    return filename


def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    """
    Split a list into chunks of specified size.
    
    Args:
        lst: List to chunk
        chunk_size: Size of each chunk
        
    Returns:
        List of chunks
    """
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]


def save_documents_json(documents: List[Any], output_path: str) -> None:
    """
    Save documents to JSON file.
    
    Args:
        documents: List of Document objects
        output_path: Path to save JSON file
    """
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data = [
        {
            'id': generate_document_id(doc.page_content, doc.metadata),
            'content': doc.page_content,
            'metadata': doc.metadata,
            'timestamp': datetime.now().isoformat()
        }
        for doc in documents
    ]
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_documents_json(input_path: str) -> List[Dict[str, Any]]:
    """
    Load documents from JSON file.
    
    Args:
        input_path: Path to JSON file
        
    Returns:
        List of document dictionaries
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_file_size(size_bytes: int) -> str:
    """
    Format file size in human-readable format.
    
    Args:
        size_bytes: Size in bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.1f} PB"


def deduplicate_documents(documents: List[Any]) -> List[Any]:
    """
    Remove duplicate documents based on content hash.
    
    Args:
        documents: List of Document objects
        
    Returns:
        Deduplicated list of documents
    """
    seen_hashes = set()
    unique_docs = []
    
    for doc in documents:
        doc_hash = generate_document_id(doc.page_content)
        if doc_hash not in seen_hashes:
            seen_hashes.add(doc_hash)
            unique_docs.append(doc)
    
    return unique_docs


def merge_metadata(base_metadata: Dict, additional_metadata: Dict) -> Dict:
    """
    Merge two metadata dictionaries, with additional_metadata taking precedence.
    
    Args:
        base_metadata: Base metadata dictionary
        additional_metadata: Additional metadata to merge
        
    Returns:
        Merged metadata dictionary
    """
    merged = base_metadata.copy()
    merged.update(additional_metadata)
    return merged


def validate_url(url: str) -> bool:
    """
    Validate if a string is a valid URL.
    
    Args:
        url: URL string to validate
        
    Returns:
        True if valid, False otherwise
    """
    from urllib.parse import urlparse
    
    try:
        result = urlparse(url)
        return all([result.scheme, result.netloc])
    except Exception:
        return False


def extract_domain(url: str) -> str:
    """
    Extract domain from URL.
    
    Args:
        url: URL string
        
    Returns:
        Domain name
    """
    from urllib.parse import urlparse
    
    parsed = urlparse(url)
    return parsed.netloc


def is_arxiv_url(url: str) -> bool:
    """
    Check if URL is an arXiv URL.
    
    Args:
        url: URL to check
        
    Returns:
        True if arXiv URL, False otherwise
    """
    return 'arxiv.org' in url.lower()


def extract_arxiv_id(url: str) -> str:
    """
    Extract arXiv ID from arXiv URL.
    
    Args:
        url: arXiv URL
        
    Returns:
        arXiv ID (e.g., "2103.00020")
    """
    # Handle URLs like https://arxiv.org/abs/2103.00020
    import re
    match = re.search(r'arxiv\.org/(?:abs|pdf)/(\d+\.\d+)', url)
    if match:
        return match.group(1)
    return url


def get_file_extension(path: str) -> str:
    """
    Get file extension from path.
    
    Args:
        path: File path
        
    Returns:
        File extension (lowercase, without dot)
    """
    return Path(path).suffix.lower().lstrip('.')


def is_supported_file_type(path: str) -> bool:
    """
    Check if file type is supported for ingestion.
    
    Args:
        path: File path
        
    Returns:
        True if supported, False otherwise
    """
    supported_extensions = {
        'pdf', 'txt', 'md', 'html', 'htm',
        'doc', 'docx', 'rtf',
        'csv', 'json', 'xml',
        'py', 'js', 'java', 'cpp', 'c', 'h'
    }
    
    ext = get_file_extension(path)
    return ext in supported_extensions

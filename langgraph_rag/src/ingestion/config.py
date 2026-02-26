# src/ingestion/config.py
"""
Configuration management for the ingestion module.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


class IngestionConfig:
    """Configuration for document ingestion."""
    
    # Chunking defaults
    DEFAULT_CHUNK_SIZE: int = int(os.getenv('DEFAULT_CHUNK_SIZE', '500'))
    DEFAULT_CHUNK_OVERLAP: int = int(os.getenv('DEFAULT_CHUNK_OVERLAP', '50'))
    DEFAULT_ENCODING_NAME: str = os.getenv('DEFAULT_ENCODING_NAME', 'cl100k_base')
    
    # AWS Configuration
    AWS_ACCESS_KEY_ID: Optional[str] = os.getenv('AWS_ACCESS_KEY_ID')
    AWS_SECRET_ACCESS_KEY: Optional[str] = os.getenv('AWS_SECRET_ACCESS_KEY')
    AWS_DEFAULT_REGION: str = os.getenv('AWS_DEFAULT_REGION', 'us-east-1')
    
    # Google Drive Configuration
    GOOGLE_DRIVE_CREDENTIALS: Optional[str] = os.getenv('GOOGLE_DRIVE_CREDENTIALS')
    
    # API Configuration
    API_HOST: str = os.getenv('API_HOST', '0.0.0.0')
    API_PORT: int = int(os.getenv('API_PORT', '5000'))
    API_DEBUG: bool = os.getenv('FLASK_DEBUG', 'False').lower() == 'true'
    
    # Logging
    LOG_LEVEL: str = os.getenv('LOG_LEVEL', 'INFO')
    
    @classmethod
    def get_aws_credentials(cls) -> dict:
        """Get AWS credentials from environment."""
        credentials = {}
        if cls.AWS_ACCESS_KEY_ID:
            credentials['aws_access_key_id'] = cls.AWS_ACCESS_KEY_ID
        if cls.AWS_SECRET_ACCESS_KEY:
            credentials['aws_secret_access_key'] = cls.AWS_SECRET_ACCESS_KEY
        if cls.AWS_DEFAULT_REGION:
            credentials['region_name'] = cls.AWS_DEFAULT_REGION
        return credentials
    
    @classmethod
    def validate_google_drive_credentials(cls) -> bool:
        """Check if Google Drive credentials are configured."""
        if not cls.GOOGLE_DRIVE_CREDENTIALS:
            return False
        
        credentials_path = Path(cls.GOOGLE_DRIVE_CREDENTIALS)
        return credentials_path.exists()
    
    @classmethod
    def get_google_drive_credentials_path(cls) -> Optional[str]:
        """Get Google Drive credentials path if valid."""
        if cls.validate_google_drive_credentials():
            return cls.GOOGLE_DRIVE_CREDENTIALS
        return None


# Singleton instance
config = IngestionConfig()

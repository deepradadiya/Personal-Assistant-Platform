"""
Configuration for Search Service
"""

import os
from typing import Dict, List
from pydantic import BaseSettings

class SearchServiceConfig(BaseSettings):
    """Search Service configuration"""
    
    # Service Information
    SERVICE_NAME: str = "search-service"
    SERVICE_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8003
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/ai_platform")
    
    # Vector Search Configuration
    VECTOR_DIMENSION: int = 768  # BERT/Sentence-BERT embedding dimension
    FAISS_INDEX_TYPE: str = "IVF"  # IVF, HNSW, Flat
    FAISS_NLIST: int = 100  # Number of clusters for IVF
    FAISS_NPROBE: int = 10  # Number of clusters to search
    
    # Text Search Configuration
    ELASTICSEARCH_URL: str = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    ELASTICSEARCH_INDEX: str = "ai_platform_content"
    
    # Embedding Models
    SENTENCE_TRANSFORMER_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    
    # Search Parameters
    DEFAULT_SEARCH_LIMIT: int = 10
    MAX_SEARCH_LIMIT: int = 100
    SIMILARITY_THRESHOLD: float = 0.5
    
    # Hybrid Search Weights
    VECTOR_SEARCH_WEIGHT: float = 0.7
    TEXT_SEARCH_WEIGHT: float = 0.3
    
    # Index Management
    INDEX_REBUILD_BATCH_SIZE: int = 1000
    AUTO_INDEX_UPDATE: bool = True
    INDEX_UPDATE_INTERVAL_HOURS: int = 24
    
    # Performance
    REQUEST_TIMEOUT: int = 15  # seconds
    MAX_CONCURRENT_REQUESTS: int = 50
    
    # Caching
    ENABLE_SEARCH_CACHING: bool = True
    CACHE_TTL_SECONDS: int = 1800  # 30 minutes
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Monitoring
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9093
    
    class Config:
        env_file = ".env"

# Global configuration instance
config = SearchServiceConfig()
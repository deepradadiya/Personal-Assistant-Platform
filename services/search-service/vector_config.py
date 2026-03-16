"""
Configuration for Enhanced Vector Search Service
"""

import os
from typing import Optional
from pydantic import BaseSettings

class VectorSearchConfig(BaseSettings):
    """Configuration for Vector Search Service"""
    
    # Service Configuration
    service_name: str = "enhanced-vector-search-service"
    service_version: str = "2.0.0"
    host: str = "0.0.0.0"
    port: int = 8002
    debug: bool = False
    
    # Database Configuration
    database_url: str = "postgresql://user:password@localhost:5432/ai_platform"
    
    # FAISS Configuration
    faiss_index_type: str = "hnsw"  # flat, ivf, hnsw, pq
    faiss_embedding_dim: int = 384
    faiss_index_path: str = "/tmp/faiss_vector_index"
    faiss_nlist: int = 100  # For IVF index
    faiss_nprobe: int = 10  # For IVF index
    faiss_use_gpu: bool = False
    
    # Multimodal Service Configuration
    multimodal_service_url: str = "http://localhost:8001"
    multimodal_service_timeout: int = 300
    
    # Embedding Manager Configuration
    embedding_batch_size: int = 32
    embedding_max_retries: int = 3
    embedding_retry_delay: float = 1.0
    
    # Search Configuration
    default_search_k: int = 10
    max_search_k: int = 100
    search_timeout: int = 30
    
    # Performance Configuration
    max_concurrent_requests: int = 100
    background_task_workers: int = 4
    index_save_interval: int = 100  # Save index every N additions
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Security Configuration
    enable_cors: bool = True
    cors_origins: list = ["*"]
    
    # Monitoring Configuration
    enable_metrics: bool = True
    metrics_port: int = 9090
    
    class Config:
        env_file = ".env"
        env_prefix = "VECTOR_SEARCH_"

# Global configuration instance
config = VectorSearchConfig()

# Index type configurations
INDEX_CONFIGS = {
    "flat": {
        "description": "Exact search using L2 distance",
        "best_for": "Small datasets (<10K vectors)",
        "memory_usage": "High",
        "search_speed": "Slow",
        "accuracy": "Perfect"
    },
    "ivf": {
        "description": "Inverted file index for approximate search",
        "best_for": "Medium datasets (10K-1M vectors)",
        "memory_usage": "Medium",
        "search_speed": "Fast",
        "accuracy": "High",
        "parameters": {
            "nlist": "Number of clusters (default: 100)",
            "nprobe": "Number of clusters to search (default: 10)"
        }
    },
    "hnsw": {
        "description": "Hierarchical Navigable Small World",
        "best_for": "Large datasets (>100K vectors)",
        "memory_usage": "Medium-High",
        "search_speed": "Very Fast",
        "accuracy": "High",
        "parameters": {
            "M": "Number of connections (default: 32)",
            "efConstruction": "Construction parameter (default: 200)",
            "efSearch": "Search parameter (default: 128)"
        }
    },
    "pq": {
        "description": "Product Quantization for memory efficiency",
        "best_for": "Very large datasets with memory constraints",
        "memory_usage": "Low",
        "search_speed": "Fast",
        "accuracy": "Medium",
        "parameters": {
            "m": "Number of subquantizers (default: 8)",
            "nbits": "Bits per subquantizer (default: 8)"
        }
    }
}

# Embedding model configurations
EMBEDDING_MODELS = {
    "sentence-transformers/all-MiniLM-L6-v2": {
        "dimension": 384,
        "description": "Fast and efficient, good for general use",
        "languages": ["en"],
        "max_sequence_length": 256
    },
    "sentence-transformers/all-mpnet-base-v2": {
        "dimension": 768,
        "description": "High quality embeddings, slower",
        "languages": ["en"],
        "max_sequence_length": 384
    },
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "dimension": 384,
        "description": "Multilingual support",
        "languages": ["multi"],
        "max_sequence_length": 128
    }
}

# Content type configurations
CONTENT_TYPE_CONFIGS = {
    "text": {
        "embedding_source": "text_content",
        "preprocessing": ["clean_text", "truncate"],
        "supported_tasks": ["embeddings", "analysis", "summarize"]
    },
    "image": {
        "embedding_source": "clip_features",
        "preprocessing": ["resize", "normalize"],
        "supported_tasks": ["comprehensive", "embeddings", "caption", "objects"]
    },
    "audio": {
        "embedding_source": "transcription_text",
        "preprocessing": ["transcribe", "clean_audio"],
        "supported_tasks": ["comprehensive", "transcribe", "features"]
    },
    "video": {
        "embedding_source": "frame_analysis",
        "preprocessing": ["extract_frames", "analyze_frames"],
        "supported_tasks": ["comprehensive", "frames", "analysis"]
    }
}

def get_index_config(index_type: str) -> dict:
    """Get configuration for a specific index type"""
    return INDEX_CONFIGS.get(index_type, INDEX_CONFIGS["flat"])

def get_embedding_model_config(model_name: str) -> dict:
    """Get configuration for a specific embedding model"""
    return EMBEDDING_MODELS.get(
        model_name, 
        EMBEDDING_MODELS["sentence-transformers/all-MiniLM-L6-v2"]
    )

def get_content_type_config(content_type: str) -> dict:
    """Get configuration for a specific content type"""
    return CONTENT_TYPE_CONFIGS.get(content_type, CONTENT_TYPE_CONFIGS["text"])

def validate_config() -> bool:
    """Validate configuration settings"""
    try:
        # Validate index type
        if config.faiss_index_type not in INDEX_CONFIGS:
            raise ValueError(f"Invalid index type: {config.faiss_index_type}")
        
        # Validate embedding dimension
        if config.faiss_embedding_dim <= 0:
            raise ValueError("Embedding dimension must be positive")
        
        # Validate batch size
        if config.embedding_batch_size <= 0:
            raise ValueError("Batch size must be positive")
        
        # Validate search parameters
        if config.default_search_k <= 0 or config.max_search_k <= 0:
            raise ValueError("Search k values must be positive")
        
        if config.default_search_k > config.max_search_k:
            raise ValueError("Default search k cannot be greater than max search k")
        
        return True
        
    except Exception as e:
        print(f"Configuration validation failed: {str(e)}")
        return False

# Environment-specific configurations
def get_environment_config():
    """Get environment-specific configuration"""
    env = os.getenv("ENVIRONMENT", "development").lower()
    
    if env == "production":
        return {
            "debug": False,
            "log_level": "WARNING",
            "faiss_use_gpu": True,
            "enable_metrics": True,
            "max_concurrent_requests": 200
        }
    elif env == "staging":
        return {
            "debug": False,
            "log_level": "INFO",
            "faiss_use_gpu": False,
            "enable_metrics": True,
            "max_concurrent_requests": 50
        }
    else:  # development
        return {
            "debug": True,
            "log_level": "DEBUG",
            "faiss_use_gpu": False,
            "enable_metrics": False,
            "max_concurrent_requests": 10
        }

# Apply environment-specific settings
env_config = get_environment_config()
for key, value in env_config.items():
    if hasattr(config, key):
        setattr(config, key, value)
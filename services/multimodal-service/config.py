"""
Configuration settings for the Multimodal Service
"""

import os
from typing import Dict, Any

class MultimodalConfig:
    """Configuration class for multimodal service"""
    
    # Service settings
    SERVICE_NAME = "multimodal-service"
    SERVICE_VERSION = "1.0.0"
    HOST = "0.0.0.0"
    PORT = 8000
    
    # Database settings
    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/ai_platform")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    
    # File processing settings
    MAX_FILE_SIZE_MB = {
        "image": 50,
        "audio": 100,
        "video": 500,
        "document": 100,
        "text": 10
    }
    
    SUPPORTED_FORMATS = {
        "image": [".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp"],
        "audio": [".mp3", ".wav", ".flac", ".m4a", ".ogg"],
        "video": [".mp4", ".avi", ".mov", ".mkv", ".webm"],
        "document": [".pdf", ".docx", ".doc", ".xlsx", ".csv"],
        "text": [".txt", ".md"]
    }
    
    # Model settings
    MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/model_cache")
    DEVICE = "cuda" if os.getenv("CUDA_AVAILABLE", "false").lower() == "true" else "cpu"
    
    # Processing settings
    DEFAULT_AUDIO_SAMPLE_RATE = 16000
    DEFAULT_IMAGE_SIZE = (224, 224)
    MAX_BATCH_SIZE = 10
    PROCESSING_TIMEOUT_SECONDS = 300
    
    # Temporary file settings
    TEMP_DIR = os.getenv("TEMP_DIR", "/tmp/multimodal_processing")
    CLEANUP_TEMP_FILES = True
    
    # Logging settings
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Feature extraction settings
    CLIP_MODEL = "ViT-B/32"
    WHISPER_MODEL = "base"
    SENTENCE_TRANSFORMER_MODEL = "all-MiniLM-L6-v2"
    
    # Advanced model settings
    ADVANCED_MODELS = {
        "image": {
            "blip": "Salesforce/blip-image-captioning-base",
            "detr": "facebook/detr-resnet-50",
            "vit": "google/vit-base-patch16-224"
        },
        "audio": {
            "wav2vec2": "facebook/wav2vec2-base-960h",
            "ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
            "emotion": "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"
        }
    }
    
    # Performance settings
    ENABLE_GPU_ACCELERATION = True
    ENABLE_MODEL_CACHING = True
    ENABLE_RESULT_CACHING = False
    CACHE_TTL_SECONDS = 3600
    
    # API settings
    ENABLE_CORS = True
    CORS_ORIGINS = ["*"]
    API_RATE_LIMIT = "100/minute"
    
    @classmethod
    def get_model_config(cls, content_type: str, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model"""
        
        if content_type in cls.ADVANCED_MODELS and model_name in cls.ADVANCED_MODELS[content_type]:
            return {
                "model_name": cls.ADVANCED_MODELS[content_type][model_name],
                "device": cls.DEVICE,
                "cache_dir": cls.MODEL_CACHE_DIR
            }
        
        return {
            "device": cls.DEVICE,
            "cache_dir": cls.MODEL_CACHE_DIR
        }
    
    @classmethod
    def is_supported_format(cls, file_path: str, content_type: str) -> bool:
        """Check if file format is supported for given content type"""
        
        file_extension = os.path.splitext(file_path)[1].lower()
        return file_extension in cls.SUPPORTED_FORMATS.get(content_type, [])
    
    @classmethod
    def get_max_file_size(cls, content_type: str) -> int:
        """Get maximum file size in bytes for content type"""
        
        size_mb = cls.MAX_FILE_SIZE_MB.get(content_type, 10)
        return size_mb * 1024 * 1024
    
    @classmethod
    def setup_directories(cls):
        """Setup required directories"""
        
        directories = [
            cls.MODEL_CACHE_DIR,
            cls.TEMP_DIR
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

# Environment-specific configurations
class DevelopmentConfig(MultimodalConfig):
    """Development configuration"""
    
    LOG_LEVEL = "DEBUG"
    ENABLE_RESULT_CACHING = False
    PROCESSING_TIMEOUT_SECONDS = 600  # Longer timeout for development

class ProductionConfig(MultimodalConfig):
    """Production configuration"""
    
    LOG_LEVEL = "WARNING"
    ENABLE_RESULT_CACHING = True
    CORS_ORIGINS = ["https://yourdomain.com"]
    API_RATE_LIMIT = "50/minute"
    MAX_BATCH_SIZE = 5

class TestingConfig(MultimodalConfig):
    """Testing configuration"""
    
    LOG_LEVEL = "DEBUG"
    ENABLE_MODEL_CACHING = False
    PROCESSING_TIMEOUT_SECONDS = 60
    MAX_FILE_SIZE_MB = {
        "image": 5,
        "audio": 10,
        "video": 50,
        "document": 10,
        "text": 1
    }

# Configuration factory
def get_config() -> MultimodalConfig:
    """Get configuration based on environment"""
    
    env = os.getenv("ENVIRONMENT", "development").lower()
    
    if env == "production":
        return ProductionConfig()
    elif env == "testing":
        return TestingConfig()
    else:
        return DevelopmentConfig()

# Global configuration instance
config = get_config()

# Setup directories on import
config.setup_directories()
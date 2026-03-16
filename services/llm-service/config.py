"""
Configuration for LLM Service
"""

import os
from typing import Dict, List
from pydantic import BaseSettings

class LLMServiceConfig(BaseSettings):
    """LLM Service configuration"""
    
    # Service Information
    SERVICE_NAME: str = "llm-service"
    SERVICE_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8004
    
    # Database
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/ai_platform")
    
    # Model Configuration
    DEFAULT_CHAT_MODEL: str = os.getenv("DEFAULT_CHAT_MODEL", "gpt-3.5-turbo")
    DEFAULT_SUMMARIZATION_MODEL: str = os.getenv("DEFAULT_SUMMARIZATION_MODEL", "text-davinci-003")
    DEFAULT_QA_MODEL: str = os.getenv("DEFAULT_QA_MODEL", "text-davinci-003")
    
    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    HUGGINGFACE_API_KEY: str = os.getenv("HUGGINGFACE_API_KEY", "")
    
    # Model Parameters
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    
    # Chat Configuration
    MAX_CONVERSATION_LENGTH: int = 50  # messages
    CONVERSATION_TIMEOUT_HOURS: int = 24
    
    # Summarization Configuration
    DEFAULT_MAX_SUMMARY_LENGTH: int = 150
    DEFAULT_MIN_SUMMARY_LENGTH: int = 30
    
    # QA Configuration
    MAX_CONTEXT_LENGTH: int = 4000  # tokens
    MIN_CONFIDENCE_THRESHOLD: float = 0.5
    
    # Performance
    REQUEST_TIMEOUT: int = 30  # seconds
    MAX_CONCURRENT_REQUESTS: int = 10
    
    # Caching
    ENABLE_RESPONSE_CACHING: bool = True
    CACHE_TTL_SECONDS: int = 3600  # 1 hour
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Monitoring
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9094
    
    class Config:
        env_file = ".env"

# Global configuration instance
config = LLMServiceConfig()
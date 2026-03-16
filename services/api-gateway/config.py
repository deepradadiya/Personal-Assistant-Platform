"""
Configuration for API Gateway Service
"""

import os
from typing import Dict, List
from pydantic import BaseSettings

class APIGatewayConfig(BaseSettings):
    """API Gateway configuration"""
    
    # Service Information
    SERVICE_NAME: str = "api-gateway"
    SERVICE_VERSION: str = "1.0.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # Service URLs
    MULTIMODAL_SERVICE_URL: str = os.getenv("MULTIMODAL_SERVICE_URL", "http://multimodal-service:8001")
    RECOMMENDATION_SERVICE_URL: str = os.getenv("RECOMMENDATION_SERVICE_URL", "http://recommendation-service:8002")
    SEARCH_SERVICE_URL: str = os.getenv("SEARCH_SERVICE_URL", "http://search-service:8003")
    LLM_SERVICE_URL: str = os.getenv("LLM_SERVICE_URL", "http://llm-service:8004")
    
    # Security
    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "your-secret-key-change-in-production")
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRATION_HOURS: int = 24
    
    # Rate Limiting
    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW: int = 60  # seconds
    
    # CORS
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:3001",
        "https://your-frontend-domain.com"
    ]
    
    # Timeouts
    SERVICE_TIMEOUT: int = 30  # seconds
    UPLOAD_TIMEOUT: int = 60   # seconds
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Monitoring
    ENABLE_METRICS: bool = True
    METRICS_PORT: int = 9090
    
    # Request/Response Limits
    MAX_REQUEST_SIZE: int = 50 * 1024 * 1024  # 50MB
    MAX_RESPONSE_SIZE: int = 100 * 1024 * 1024  # 100MB
    
    # Health Check
    HEALTH_CHECK_INTERVAL: int = 30  # seconds
    
    class Config:
        env_file = ".env"

# Global configuration instance
config = APIGatewayConfig()
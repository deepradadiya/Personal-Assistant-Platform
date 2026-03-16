"""
Configuration settings for the Recommendation Service
"""

import os
from typing import Dict, Any, List

class RecommendationConfig:
    """Configuration class for recommendation service"""
    
    # Service settings
    SERVICE_NAME = "recommendation-service"
    SERVICE_VERSION = "2.0.0"
    HOST = "0.0.0.0"
    PORT = 8000
    
    # Database settings
    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://admin:password@localhost:5432/ai_platform")
    REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379")
    
    # Model settings
    DEVICE = "cuda" if os.getenv("CUDA_AVAILABLE", "false").lower() == "true" else "cpu"
    MODEL_CACHE_DIR = os.getenv("MODEL_CACHE_DIR", "/tmp/recommendation_models")
    
    # Traditional model settings
    COLLABORATIVE_FILTERING = {
        "embedding_dim": 64,
        "learning_rate": 0.01,
        "epochs": 100,
        "batch_size": 256
    }
    
    CONTENT_BASED = {
        "max_features": 5000,
        "n_components": 100,
        "min_df": 2,
        "max_df": 0.95
    }
    
    # Advanced model configurations
    ADVANCED_MODELS = {
        "ncf": {
            "embedding_dim": 64,
            "hidden_dims": [128, 64, 32],
            "dropout": 0.2,
            "learning_rate": 0.001,
            "epochs": 50
        },
        "deepfm": {
            "embedding_dim": 16,
            "hidden_dims": [128, 64],
            "dropout": 0.2,
            "learning_rate": 0.001,
            "epochs": 50
        },
        "vae": {
            "hidden_dims": [600, 200],
            "latent_dim": 50,
            "dropout": 0.5,
            "learning_rate": 0.001,
            "epochs": 100,
            "beta": 1.0
        },
        "multitask": {
            "embedding_dim": 64,
            "shared_hidden_dims": [128, 64],
            "task_hidden_dims": [32, 16],
            "task_weights": {"rating": 1.0, "click": 0.5, "purchase": 2.0},
            "learning_rate": 0.001,
            "epochs": 50
        },
        "session_gru": {
            "embedding_dim": 100,
            "hidden_dim": 100,
            "num_layers": 1,
            "dropout": 0.2,
            "learning_rate": 0.001,
            "epochs": 30
        },
        "attention": {
            "embedding_dim": 64,
            "num_heads": 8,
            "num_layers": 2,
            "dropout": 0.1,
            "learning_rate": 0.001,
            "epochs": 30
        }
    }
    
    # Real-time recommendation settings
    REALTIME_CONFIG = {
        "max_history_size": 1000,
        "session_timeout_minutes": 30,
        "decay_factor": 0.95,
        "min_cooccurrence_threshold": 2,
        "trending_window_hours": 24,
        "update_interval_seconds": 300,
        "cleanup_interval_seconds": 1800
    }
    
    # Event weights for real-time processing
    EVENT_WEIGHTS = {
        "view": 1.0,
        "like": 2.0,
        "share": 3.0,
        "download": 2.5,
        "purchase": 4.0,
        "comment": 1.5,
        "bookmark": 2.0,
        "follow": 3.0
    }
    
    # Recommendation settings
    RECOMMENDATION_CONFIG = {
        "default_limit": 10,
        "max_limit": 100,
        "min_score_threshold": 0.1,
        "diversity_factor": 0.3,
        "freshness_boost": 0.2,
        "popularity_boost": 0.1
    }
    
    # Caching settings
    CACHE_CONFIG = {
        "enable_caching": True,
        "cache_ttl_seconds": 600,  # 10 minutes for real-time
        "cache_prefix": "rec:",
        "max_cache_size": 10000
    }
    
    # Training settings
    TRAINING_CONFIG = {
        "min_interactions_per_user": 5,
        "min_interactions_per_item": 3,
        "train_test_split": 0.8,
        "validation_split": 0.1,
        "negative_sampling_ratio": 1,
        "early_stopping_patience": 10,
        "save_best_model": True
    }
    
    # Evaluation metrics
    EVALUATION_METRICS = [
        "precision_at_k",
        "recall_at_k", 
        "ndcg_at_k",
        "map_at_k",
        "hit_rate_at_k",
        "coverage",
        "diversity",
        "novelty"
    ]
    
    # A/B testing configuration
    AB_TESTING = {
        "enable_ab_testing": False,
        "test_groups": ["control", "treatment_a", "treatment_b"],
        "traffic_split": [0.5, 0.25, 0.25],
        "metrics_to_track": ["ctr", "conversion_rate", "engagement_time"]
    }
    
    # Logging settings
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Performance settings
    PERFORMANCE_CONFIG = {
        "enable_gpu_acceleration": True,
        "batch_inference_size": 1000,
        "max_concurrent_requests": 100,
        "request_timeout_seconds": 30,
        "model_warmup_samples": 100
    }
    
    # Monitoring and alerting
    MONITORING_CONFIG = {
        "enable_metrics": True,
        "metrics_port": 9090,
        "health_check_interval": 60,
        "alert_thresholds": {
            "response_time_ms": 1000,
            "error_rate_percent": 5.0,
            "memory_usage_percent": 85.0,
            "cpu_usage_percent": 80.0
        }
    }
    
    @classmethod
    def get_model_config(cls, model_name: str) -> Dict[str, Any]:
        """Get configuration for a specific model"""
        return cls.ADVANCED_MODELS.get(model_name, {})
    
    @classmethod
    def get_event_weight(cls, event_type: str) -> float:
        """Get weight for a specific event type"""
        return cls.EVENT_WEIGHTS.get(event_type, 1.0)
    
    @classmethod
    def setup_directories(cls):
        """Setup required directories"""
        directories = [
            cls.MODEL_CACHE_DIR,
            os.path.join(cls.MODEL_CACHE_DIR, "checkpoints"),
            os.path.join(cls.MODEL_CACHE_DIR, "logs")
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def validate_config(cls) -> List[str]:
        """Validate configuration and return any errors"""
        errors = []
        
        # Check required environment variables
        required_vars = ["DATABASE_URL", "REDIS_URL"]
        for var in required_vars:
            if not os.getenv(var):
                errors.append(f"Missing required environment variable: {var}")
        
        # Validate model configurations
        for model_name, config in cls.ADVANCED_MODELS.items():
            if "learning_rate" not in config:
                errors.append(f"Missing learning_rate for model: {model_name}")
            if "epochs" not in config:
                errors.append(f"Missing epochs for model: {model_name}")
        
        # Validate real-time configuration
        if cls.REALTIME_CONFIG["session_timeout_minutes"] <= 0:
            errors.append("session_timeout_minutes must be positive")
        
        if cls.REALTIME_CONFIG["decay_factor"] <= 0 or cls.REALTIME_CONFIG["decay_factor"] >= 1:
            errors.append("decay_factor must be between 0 and 1")
        
        return errors

# Environment-specific configurations
class DevelopmentConfig(RecommendationConfig):
    """Development configuration"""
    
    LOG_LEVEL = "DEBUG"
    CACHE_CONFIG = {
        **RecommendationConfig.CACHE_CONFIG,
        "enable_caching": False
    }
    
    # Smaller models for faster development
    ADVANCED_MODELS = {
        model_name: {
            **config,
            "epochs": max(10, config.get("epochs", 50) // 5),
            "hidden_dims": [dim // 2 for dim in config.get("hidden_dims", [64])]
        }
        for model_name, config in RecommendationConfig.ADVANCED_MODELS.items()
    }

class ProductionConfig(RecommendationConfig):
    """Production configuration"""
    
    LOG_LEVEL = "WARNING"
    
    # Enhanced caching for production
    CACHE_CONFIG = {
        **RecommendationConfig.CACHE_CONFIG,
        "cache_ttl_seconds": 1800,  # 30 minutes
        "max_cache_size": 50000
    }
    
    # Enable A/B testing in production
    AB_TESTING = {
        **RecommendationConfig.AB_TESTING,
        "enable_ab_testing": True
    }
    
    # Stricter performance requirements
    PERFORMANCE_CONFIG = {
        **RecommendationConfig.PERFORMANCE_CONFIG,
        "request_timeout_seconds": 10,
        "max_concurrent_requests": 500
    }

class TestingConfig(RecommendationConfig):
    """Testing configuration"""
    
    LOG_LEVEL = "DEBUG"
    
    # Minimal models for testing
    ADVANCED_MODELS = {
        "ncf": {
            "embedding_dim": 8,
            "hidden_dims": [16, 8],
            "epochs": 2,
            "learning_rate": 0.01
        }
    }
    
    REALTIME_CONFIG = {
        **RecommendationConfig.REALTIME_CONFIG,
        "max_history_size": 10,
        "session_timeout_minutes": 1
    }
    
    CACHE_CONFIG = {
        **RecommendationConfig.CACHE_CONFIG,
        "enable_caching": False
    }

# Configuration factory
def get_config() -> RecommendationConfig:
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

# Validate configuration on import
config_errors = config.validate_config()
if config_errors:
    print("Configuration errors found:")
    for error in config_errors:
        print(f"  - {error}")

# Setup directories on import
config.setup_directories()
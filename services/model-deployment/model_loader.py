"""
MLflow Model Loader
Handles loading models from MLflow registry with caching and version management
"""

import logging
import os
import time
from typing import Dict, Any, Optional, List
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException
import joblib
import pickle
from datetime import datetime, timedelta
import threading
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelCache:
    """Thread-safe model cache with TTL support"""
    
    def __init__(self, max_size: int = 10, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache = {}
        self.access_times = {}
        self.load_times = {}
        self.lock = threading.RLock()
    
    def get(self, key: str) -> Optional[Any]:
        """Get model from cache if valid"""
        with self.lock:
            if key not in self.cache:
                return None
            
            # Check TTL
            if time.time() - self.load_times[key] > self.ttl_seconds:
                self._remove(key)
                return None
            
            # Update access time
            self.access_times[key] = time.time()
            return self.cache[key]
    
    def put(self, key: str, model: Any):
        """Put model in cache with LRU eviction"""
        with self.lock:
            # Remove if cache is full
            if len(self.cache) >= self.max_size and key not in self.cache:
                self._evict_lru()
            
            self.cache[key] = model
            self.access_times[key] = time.time()
            self.load_times[key] = time.time()
    
    def remove(self, key: str):
        """Remove model from cache"""
        with self.lock:
            self._remove(key)
    
    def _remove(self, key: str):
        """Internal remove without lock"""
        if key in self.cache:
            del self.cache[key]
            del self.access_times[key]
            del self.load_times[key]
    
    def _evict_lru(self):
        """Evict least recently used model"""
        if not self.access_times:
            return
        
        lru_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        self._remove(lru_key)
        logger.info(f"Evicted model from cache: {lru_key}")
    
    def clear(self):
        """Clear all cached models"""
        with self.lock:
            self.cache.clear()
            self.access_times.clear()
            self.load_times.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'ttl_seconds': self.ttl_seconds,
                'models': list(self.cache.keys()),
                'load_times': dict(self.load_times),
                'access_times': dict(self.access_times)
            }

class MLflowModelLoader:
    """MLflow model loader with caching and version management"""
    
    def __init__(self, mlflow_tracking_uri: str = None, cache_size: int = 10, cache_ttl: int = 3600):
        self.mlflow_tracking_uri = mlflow_tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        self.client = None
        self.cache = ModelCache(max_size=cache_size, ttl_seconds=cache_ttl)
        self.model_metadata = {}
        self._initialize_mlflow()
    
    def _initialize_mlflow(self):
        """Initialize MLflow client"""
        try:
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            self.client = MlflowClient(tracking_uri=self.mlflow_tracking_uri)
            logger.info(f"Initialized MLflow client with URI: {self.mlflow_tracking_uri}")
        except Exception as e:
            logger.error(f"Failed to initialize MLflow client: {str(e)}")
            raise
    
    def load_model(self, model_name: str, version: str = None, stage: str = None, 
                   alias: str = None) -> Dict[str, Any]:
        """Load model from MLflow registry"""
        # Create cache key
        cache_key = self._create_cache_key(model_name, version, stage, alias)
        
        # Try to get from cache first
        cached_model = self.cache.get(cache_key)
        if cached_model:
            logger.info(f"Loaded model from cache: {cache_key}")
            return cached_model
        
        try:
            # Load model from MLflow
            model_info = self._get_model_info(model_name, version, stage, alias)
            model_uri = model_info['model_uri']
            
            logger.info(f"Loading model from MLflow: {model_uri}")
            start_time = time.time()
            
            # Load the model
            model = mlflow.pyfunc.load_model(model_uri)
            
            load_time = time.time() - start_time
            
            # Prepare model package
            model_package = {
                'model': model,
                'metadata': model_info,
                'load_time': load_time,
                'loaded_at': datetime.now().isoformat(),
                'cache_key': cache_key
            }
            
            # Cache the model
            self.cache.put(cache_key, model_package)
            
            # Store metadata
            self.model_metadata[cache_key] = model_info
            
            logger.info(f"Model loaded successfully in {load_time:.2f}s: {cache_key}")
            return model_package
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            raise
    
    def _get_model_info(self, model_name: str, version: str = None, 
                       stage: str = None, alias: str = None) -> Dict[str, Any]:
        """Get model information from MLflow registry"""
        try:
            if version:
                # Load specific version
                model_version = self.client.get_model_version(model_name, version)
                model_uri = f"models:/{model_name}/{version}"
            elif stage:
                # Load from stage
                versions = self.client.get_latest_versions(model_name, stages=[stage])
                if not versions:
                    raise ValueError(f"No model found in stage '{stage}' for {model_name}")
                model_version = versions[0]
                model_uri = f"models:/{model_name}/{stage}"
            elif alias:
                # Load by alias
                model_uri = f"models:/{model_name}@{alias}"
                # Get version info for alias
                model_version = self.client.get_model_version_by_alias(model_name, alias)
            else:
                # Load latest version
                versions = self.client.get_latest_versions(model_name)
                if not versions:
                    raise ValueError(f"No versions found for model {model_name}")
                model_version = versions[0]
                model_uri = f"models:/{model_name}/latest"
            
            # Get run information
            run = self.client.get_run(model_version.run_id)
            
            return {
                'model_name': model_name,
                'version': model_version.version,
                'stage': model_version.current_stage,
                'status': model_version.status,
                'model_uri': model_uri,
                'run_id': model_version.run_id,
                'creation_timestamp': model_version.creation_timestamp,
                'last_updated_timestamp': model_version.last_updated_timestamp,
                'description': model_version.description,
                'tags': dict(model_version.tags) if model_version.tags else {},
                'metrics': run.data.metrics,
                'params': run.data.params,
                'source': model_version.source
            }
            
        except Exception as e:
            logger.error(f"Failed to get model info: {str(e)}")
            raise
    
    def _create_cache_key(self, model_name: str, version: str = None, 
                         stage: str = None, alias: str = None) -> str:
        """Create cache key for model"""
        if version:
            return f"{model_name}:v{version}"
        elif stage:
            return f"{model_name}:{stage}"
        elif alias:
            return f"{model_name}@{alias}"
        else:
            return f"{model_name}:latest"
    
    def list_models(self) -> List[Dict[str, Any]]:
        """List all registered models"""
        try:
            models = self.client.list_registered_models()
            model_list = []
            
            for model in models:
                model_info = {
                    'name': model.name,
                    'creation_timestamp': model.creation_timestamp,
                    'last_updated_timestamp': model.last_updated_timestamp,
                    'description': model.description,
                    'tags': dict(model.tags) if model.tags else {},
                    'latest_versions': []
                }
                
                for version in model.latest_versions:
                    version_info = {
                        'version': version.version,
                        'stage': version.current_stage,
                        'status': version.status,
                        'creation_timestamp': version.creation_timestamp
                    }
                    model_info['latest_versions'].append(version_info)
                
                model_list.append(model_info)
            
            return model_list
            
        except Exception as e:
            logger.error(f"Failed to list models: {str(e)}")
            return []
    
    def get_model_versions(self, model_name: str) -> List[Dict[str, Any]]:
        """Get all versions of a specific model"""
        try:
            versions = self.client.search_model_versions(f"name='{model_name}'")
            version_list = []
            
            for version in versions:
                version_info = {
                    'version': version.version,
                    'stage': version.current_stage,
                    'status': version.status,
                    'creation_timestamp': version.creation_timestamp,
                    'last_updated_timestamp': version.last_updated_timestamp,
                    'description': version.description,
                    'tags': dict(version.tags) if version.tags else {},
                    'run_id': version.run_id,
                    'source': version.source
                }
                version_list.append(version_info)
            
            # Sort by version number (descending)
            version_list.sort(key=lambda x: int(x['version']), reverse=True)
            return version_list
            
        except Exception as e:
            logger.error(f"Failed to get model versions: {str(e)}")
            return []
    
    def reload_model(self, cache_key: str) -> Dict[str, Any]:
        """Reload model from MLflow (bypass cache)"""
        # Remove from cache
        self.cache.remove(cache_key)
        
        # Parse cache key to get model info
        if ':v' in cache_key:
            model_name, version = cache_key.split(':v')
            return self.load_model(model_name, version=version)
        elif '@' in cache_key:
            model_name, alias = cache_key.split('@')
            return self.load_model(model_name, alias=alias)
        elif ':' in cache_key:
            model_name, stage = cache_key.split(':')
            if stage == 'latest':
                return self.load_model(model_name)
            else:
                return self.load_model(model_name, stage=stage)
        else:
            return self.load_model(cache_key)
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return self.cache.get_stats()
    
    def clear_cache(self):
        """Clear model cache"""
        self.cache.clear()
        self.model_metadata.clear()
        logger.info("Model cache cleared")
    
    def health_check(self) -> Dict[str, Any]:
        """Health check for model loader"""
        try:
            # Test MLflow connection
            self.client.list_registered_models(max_results=1)
            
            return {
                'status': 'healthy',
                'mlflow_uri': self.mlflow_tracking_uri,
                'cache_stats': self.get_cache_stats(),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                'status': 'unhealthy',
                'error': str(e),
                'mlflow_uri': self.mlflow_tracking_uri,
                'timestamp': datetime.now().isoformat()
            }

# Global model loader instance
_model_loader_instance = None

def get_model_loader() -> MLflowModelLoader:
    """Get singleton model loader instance"""
    global _model_loader_instance
    if _model_loader_instance is None:
        _model_loader_instance = MLflowModelLoader()
    return _model_loader_instance
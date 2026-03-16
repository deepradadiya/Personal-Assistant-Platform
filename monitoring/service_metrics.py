"""
Service Metrics Integration
Middleware and decorators for integrating Prometheus metrics into services
"""

import time
import functools
import logging
from typing import Callable, Any, Optional
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import asyncio

logger = logging.getLogger(__name__)

# Global metrics instances
request_count = Counter(
    'http_requests_total',
    'Total HTTP requests',
    ['method', 'endpoint', 'status_code']
)

request_duration = Histogram(
    'http_request_duration_seconds',
    'HTTP request duration',
    ['method', 'endpoint']
)

active_requests = Gauge(
    'http_requests_active',
    'Active HTTP requests',
    ['method', 'endpoint']
)

class PrometheusMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware for Prometheus metrics collection"""
    
    def __init__(self, app, service_name: str = "unknown"):
        super().__init__(app)
        self.service_name = service_name
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Extract endpoint and method
        method = request.method
        endpoint = self._get_endpoint_name(request)
        
        # Track active requests
        active_requests.labels(method=method, endpoint=endpoint).inc()
        
        # Start timing
        start_time = time.time()
        
        try:
            # Process request
            response = await call_next(request)
            status_code = response.status_code
            
        except Exception as e:
            # Handle exceptions
            logger.error(f"Request failed: {str(e)}")
            status_code = 500
            raise
        
        finally:
            # Record metrics
            duration = time.time() - start_time
            
            request_count.labels(
                method=method,
                endpoint=endpoint,
                status_code=status_code
            ).inc()
            
            request_duration.labels(
                method=method,
                endpoint=endpoint
            ).observe(duration)
            
            active_requests.labels(method=method, endpoint=endpoint).dec()
        
        return response
    
    def _get_endpoint_name(self, request: Request) -> str:
        """Extract endpoint name from request"""
        path = request.url.path
        
        # Normalize path parameters
        if hasattr(request, 'path_info'):
            path = request.path_info
        
        # Remove query parameters
        if '?' in path:
            path = path.split('?')[0]
        
        # Normalize common patterns
        path = self._normalize_path(path)
        
        return path
    
    def _normalize_path(self, path: str) -> str:
        """Normalize path for consistent metrics"""
        # Replace UUIDs and IDs with placeholders
        import re
        
        # UUID pattern
        path = re.sub(r'/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', '/{uuid}', path)
        
        # Numeric IDs
        path = re.sub(r'/\d+', '/{id}', path)
        
        # Version numbers
        path = re.sub(r'/v\d+', '/v{version}', path)
        
        return path

def metrics_endpoint():
    """Create metrics endpoint for FastAPI"""
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    
    def get_metrics():
        return PlainTextResponse(
            generate_latest(),
            media_type=CONTENT_TYPE_LATEST
        )
    
    return get_metrics

def timed_operation(operation_name: str, labels: dict = None):
    """Decorator for timing operations"""
    def decorator(func: Callable) -> Callable:
        # Create operation-specific histogram
        histogram = Histogram(
            f'{operation_name}_duration_seconds',
            f'Duration of {operation_name} operations',
            list(labels.keys()) if labels else []
        )
        
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                label_values = [labels[key] for key in labels.keys()] if labels else []
                
                with histogram.labels(*label_values).time():
                    return await func(*args, **kwargs)
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                label_values = [labels[key] for key in labels.keys()] if labels else []
                
                with histogram.labels(*label_values).time():
                    return func(*args, **kwargs)
            return sync_wrapper
    
    return decorator

def count_operations(operation_name: str, labels: dict = None):
    """Decorator for counting operations"""
    def decorator(func: Callable) -> Callable:
        # Create operation-specific counter
        counter = Counter(
            f'{operation_name}_total',
            f'Total {operation_name} operations',
            list(labels.keys()) + ['status'] if labels else ['status']
        )
        
        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                label_values = [labels[key] for key in labels.keys()] if labels else []
                
                try:
                    result = await func(*args, **kwargs)
                    counter.labels(*label_values, status='success').inc()
                    return result
                except Exception as e:
                    counter.labels(*label_values, status='error').inc()
                    raise
            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                label_values = [labels[key] for key in labels.keys()] if labels else []
                
                try:
                    result = func(*args, **kwargs)
                    counter.labels(*label_values, status='success').inc()
                    return result
                except Exception as e:
                    counter.labels(*label_values, status='error').inc()
                    raise
            return sync_wrapper
    
    return decorator

class ModelMetrics:
    """Metrics collection for ML models"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        
        self.inference_duration = Histogram(
            'model_inference_duration_seconds',
            'Model inference duration',
            ['model_name', 'model_version']
        )
        
        self.prediction_count = Counter(
            'model_predictions_total',
            'Total model predictions',
            ['model_name', 'model_version', 'status']
        )
        
        self.cache_hits = Counter(
            'model_cache_hits_total',
            'Model cache hits',
            ['model_name']
        )
        
        self.cache_misses = Counter(
            'model_cache_misses_total',
            'Model cache misses',
            ['model_name']
        )
    
    def record_inference(self, model_version: str, duration: float, success: bool = True):
        """Record model inference metrics"""
        status = 'success' if success else 'error'
        
        self.inference_duration.labels(
            model_name=self.model_name,
            model_version=model_version
        ).observe(duration)
        
        self.prediction_count.labels(
            model_name=self.model_name,
            model_version=model_version,
            status=status
        ).inc()
    
    def record_cache_hit(self):
        """Record cache hit"""
        self.cache_hits.labels(model_name=self.model_name).inc()
    
    def record_cache_miss(self):
        """Record cache miss"""
        self.cache_misses.labels(model_name=self.model_name).inc()

class BusinessMetrics:
    """Business-specific metrics collection"""
    
    def __init__(self):
        self.user_sessions = Counter(
            'user_sessions_total',
            'Total user sessions',
            ['session_type']
        )
        
        self.content_uploads = Counter(
            'content_uploads_total',
            'Total content uploads',
            ['content_type', 'status']
        )
        
        self.search_requests = Counter(
            'search_requests_total',
            'Total search requests',
            ['search_type', 'status']
        )
        
        self.recommendation_requests = Counter(
            'recommendation_requests_total',
            'Total recommendation requests',
            ['algorithm', 'status']
        )
        
        self.recommendation_accuracy = Gauge(
            'recommendation_accuracy',
            'Recommendation accuracy',
            ['algorithm']
        )
        
        self.click_through_rate = Gauge(
            'recommendation_click_through_rate',
            'Recommendation click-through rate',
            ['algorithm']
        )
    
    def record_user_session(self, session_type: str = 'web'):
        """Record user session"""
        self.user_sessions.labels(session_type=session_type).inc()
    
    def record_content_upload(self, content_type: str, success: bool = True):
        """Record content upload"""
        status = 'success' if success else 'error'
        self.content_uploads.labels(
            content_type=content_type,
            status=status
        ).inc()
    
    def record_search_request(self, search_type: str, success: bool = True):
        """Record search request"""
        status = 'success' if success else 'error'
        self.search_requests.labels(
            search_type=search_type,
            status=status
        ).inc()
    
    def record_recommendation_request(self, algorithm: str, success: bool = True):
        """Record recommendation request"""
        status = 'success' if success else 'error'
        self.recommendation_requests.labels(
            algorithm=algorithm,
            status=status
        ).inc()
    
    def update_recommendation_accuracy(self, algorithm: str, accuracy: float):
        """Update recommendation accuracy"""
        self.recommendation_accuracy.labels(algorithm=algorithm).set(accuracy)
    
    def update_click_through_rate(self, algorithm: str, ctr: float):
        """Update click-through rate"""
        self.click_through_rate.labels(algorithm=algorithm).set(ctr)

def setup_metrics_server(port: int = 8000, endpoint: str = "/metrics"):
    """Setup metrics server for a FastAPI application"""
    from fastapi import FastAPI
    
    def add_metrics_to_app(app: FastAPI, service_name: str = "unknown"):
        # Add Prometheus middleware
        app.add_middleware(PrometheusMiddleware, service_name=service_name)
        
        # Add metrics endpoint
        app.get(endpoint)(metrics_endpoint())
        
        return app
    
    return add_metrics_to_app

# Global instances for easy access
business_metrics = BusinessMetrics()

def get_model_metrics(model_name: str) -> ModelMetrics:
    """Get or create model metrics instance"""
    if not hasattr(get_model_metrics, '_instances'):
        get_model_metrics._instances = {}
    
    if model_name not in get_model_metrics._instances:
        get_model_metrics._instances[model_name] = ModelMetrics(model_name)
    
    return get_model_metrics._instances[model_name]
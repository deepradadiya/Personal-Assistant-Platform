"""
Prometheus Metrics Exporter
Collects and exports metrics for all services in the AI platform
"""

import time
import logging
from typing import Dict, Any, Optional
from prometheus_client import Counter, Histogram, Gauge, Info, start_http_server
from prometheus_client.core import CollectorRegistry
import threading
from datetime import datetime
import psutil
import requests
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ServiceConfig:
    """Configuration for a monitored service"""
    name: str
    url: str
    health_endpoint: str = "/health"
    metrics_endpoint: str = "/metrics"
    enabled: bool = True

class MetricsExporter:
    """Main metrics exporter class"""
    
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()
        self.services = {}
        self.running = False
        self.collection_thread = None
        
        # Initialize metrics
        self._init_metrics()
        
        # Service configurations
        self._init_service_configs()
    
    def _init_metrics(self):
        """Initialize Prometheus metrics"""
        
        # API Gateway Metrics
        self.api_requests_total = Counter(
            'api_requests_total',
            'Total number of API requests',
            ['service', 'endpoint', 'method', 'status'],
            registry=self.registry
        )
        
        self.api_request_duration = Histogram(
            'api_request_duration_seconds',
            'API request duration in seconds',
            ['service', 'endpoint', 'method'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            registry=self.registry
        )
        
        # Model Inference Metrics
        self.model_inference_duration = Histogram(
            'model_inference_duration_seconds',
            'Model inference duration in seconds',
            ['model_name', 'model_version', 'service'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
            registry=self.registry
        )
        
        self.model_predictions_total = Counter(
            'model_predictions_total',
            'Total number of model predictions',
            ['model_name', 'model_version', 'service', 'status'],
            registry=self.registry
        )
        
        self.model_cache_hits = Counter(
            'model_cache_hits_total',
            'Total number of model cache hits',
            ['model_name', 'cache_type'],
            registry=self.registry
        )
        
        self.model_cache_misses = Counter(
            'model_cache_misses_total',
            'Total number of model cache misses',
            ['model_name', 'cache_type'],
            registry=self.registry
        )
        
        # Recommendation System Metrics
        self.recommendation_requests_total = Counter(
            'recommendation_requests_total',
            'Total number of recommendation requests',
            ['user_type', 'algorithm', 'status'],
            registry=self.registry
        )
        
        self.recommendation_accuracy = Gauge(
            'recommendation_accuracy',
            'Recommendation accuracy score',
            ['algorithm', 'time_window'],
            registry=self.registry
        )
        
        self.recommendation_click_through_rate = Gauge(
            'recommendation_click_through_rate',
            'Recommendation click-through rate',
            ['algorithm', 'position_range'],
            registry=self.registry
        )
        
        self.recommendation_diversity = Gauge(
            'recommendation_diversity_score',
            'Recommendation diversity score',
            ['algorithm'],
            registry=self.registry
        )
        
        # Search Service Metrics
        self.search_requests_total = Counter(
            'search_requests_total',
            'Total number of search requests',
            ['search_type', 'status'],
            registry=self.registry
        )
        
        self.search_duration = Histogram(
            'search_duration_seconds',
            'Search request duration in seconds',
            ['search_type'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
            registry=self.registry
        )
        
        self.search_results_count = Histogram(
            'search_results_count',
            'Number of search results returned',
            ['search_type'],
            buckets=[0, 1, 5, 10, 25, 50, 100, 250, 500, 1000],
            registry=self.registry
        )
        
        # System Health Metrics
        self.service_up = Gauge(
            'service_up',
            'Service availability (1 = up, 0 = down)',
            ['service'],
            registry=self.registry
        )
        
        self.service_response_time = Gauge(
            'service_response_time_seconds',
            'Service response time in seconds',
            ['service'],
            registry=self.registry
        )
        
        # System Resource Metrics
        self.cpu_usage_percent = Gauge(
            'cpu_usage_percent',
            'CPU usage percentage',
            ['service'],
            registry=self.registry
        )
        
        self.memory_usage_bytes = Gauge(
            'memory_usage_bytes',
            'Memory usage in bytes',
            ['service'],
            registry=self.registry
        )
        
        self.disk_usage_percent = Gauge(
            'disk_usage_percent',
            'Disk usage percentage',
            ['service', 'mount_point'],
            registry=self.registry
        )
        
        # Streaming Metrics
        self.kafka_messages_produced = Counter(
            'kafka_messages_produced_total',
            'Total number of Kafka messages produced',
            ['topic', 'service'],
            registry=self.registry
        )
        
        self.kafka_messages_consumed = Counter(
            'kafka_messages_consumed_total',
            'Total number of Kafka messages consumed',
            ['topic', 'consumer_group'],
            registry=self.registry
        )
        
        self.event_processing_duration = Histogram(
            'event_processing_duration_seconds',
            'Event processing duration in seconds',
            ['event_type', 'processor'],
            buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0],
            registry=self.registry
        )
        
        # Business Metrics
        self.user_sessions_total = Counter(
            'user_sessions_total',
            'Total number of user sessions',
            ['session_type'],
            registry=self.registry
        )
        
        self.content_uploads_total = Counter(
            'content_uploads_total',
            'Total number of content uploads',
            ['content_type', 'status'],
            registry=self.registry
        )
        
        self.model_retraining_total = Counter(
            'model_retraining_total',
            'Total number of model retraining events',
            ['model_name', 'trigger_type', 'status'],
            registry=self.registry
        )
    
    def _init_service_configs(self):
        """Initialize service configurations"""
        self.services = {
            'api-gateway': ServiceConfig(
                name='api-gateway',
                url='http://api-gateway:8000',
                health_endpoint='/health'
            ),
            'recommendation-service': ServiceConfig(
                name='recommendation-service',
                url='http://recommendation-service:8000',
                health_endpoint='/health'
            ),
            'search-service': ServiceConfig(
                name='search-service',
                url='http://search-service:8000',
                health_endpoint='/health'
            ),
            'multimodal-service': ServiceConfig(
                name='multimodal-service',
                url='http://multimodal-service:8000',
                health_endpoint='/health'
            ),
            'llm-service': ServiceConfig(
                name='llm-service',
                url='http://llm-service:8000',
                health_endpoint='/health'
            ),
            'model-deployment': ServiceConfig(
                name='model-deployment',
                url='http://model-inference:8000',
                health_endpoint='/health'
            ),
            'streaming-processor': ServiceConfig(
                name='streaming-processor',
                url='http://event-processor:8000',
                health_endpoint='/health'
            )
        }
    
    def record_api_request(self, service: str, endpoint: str, method: str, 
                          status: str, duration: float):
        """Record API request metrics"""
        self.api_requests_total.labels(
            service=service, endpoint=endpoint, method=method, status=status
        ).inc()
        
        self.api_request_duration.labels(
            service=service, endpoint=endpoint, method=method
        ).observe(duration)
    
    def record_model_inference(self, model_name: str, model_version: str, 
                             service: str, duration: float, status: str = 'success'):
        """Record model inference metrics"""
        self.model_inference_duration.labels(
            model_name=model_name, model_version=model_version, service=service
        ).observe(duration)
        
        self.model_predictions_total.labels(
            model_name=model_name, model_version=model_version, 
            service=service, status=status
        ).inc()
    
    def record_cache_hit(self, model_name: str, cache_type: str = 'model'):
        """Record cache hit"""
        self.model_cache_hits.labels(
            model_name=model_name, cache_type=cache_type
        ).inc()
    
    def record_cache_miss(self, model_name: str, cache_type: str = 'model'):
        """Record cache miss"""
        self.model_cache_misses.labels(
            model_name=model_name, cache_type=cache_type
        ).inc()
    
    def record_recommendation_request(self, user_type: str, algorithm: str, 
                                    status: str = 'success'):
        """Record recommendation request"""
        self.recommendation_requests_total.labels(
            user_type=user_type, algorithm=algorithm, status=status
        ).inc()
    
    def update_recommendation_accuracy(self, algorithm: str, accuracy: float, 
                                     time_window: str = '1h'):
        """Update recommendation accuracy"""
        self.recommendation_accuracy.labels(
            algorithm=algorithm, time_window=time_window
        ).set(accuracy)
    
    def update_click_through_rate(self, algorithm: str, ctr: float, 
                                position_range: str = 'top_5'):
        """Update click-through rate"""
        self.recommendation_click_through_rate.labels(
            algorithm=algorithm, position_range=position_range
        ).set(ctr)
    
    def record_search_request(self, search_type: str, duration: float, 
                            results_count: int, status: str = 'success'):
        """Record search request metrics"""
        self.search_requests_total.labels(
            search_type=search_type, status=status
        ).inc()
        
        self.search_duration.labels(search_type=search_type).observe(duration)
        self.search_results_count.labels(search_type=search_type).observe(results_count)
    
    def record_kafka_message_produced(self, topic: str, service: str):
        """Record Kafka message produced"""
        self.kafka_messages_produced.labels(topic=topic, service=service).inc()
    
    def record_kafka_message_consumed(self, topic: str, consumer_group: str):
        """Record Kafka message consumed"""
        self.kafka_messages_consumed.labels(
            topic=topic, consumer_group=consumer_group
        ).inc()
    
    def record_event_processing(self, event_type: str, processor: str, duration: float):
        """Record event processing duration"""
        self.event_processing_duration.labels(
            event_type=event_type, processor=processor
        ).observe(duration)
    
    def start_collection(self, interval: int = 30):
        """Start metrics collection"""
        self.running = True
        self.collection_thread = threading.Thread(
            target=self._collect_metrics_loop, args=(interval,), daemon=True
        )
        self.collection_thread.start()
        logger.info(f"Started metrics collection with {interval}s interval")
    
    def stop_collection(self):
        """Stop metrics collection"""
        self.running = False
        if self.collection_thread:
            self.collection_thread.join()
        logger.info("Stopped metrics collection")
    
    def _collect_metrics_loop(self, interval: int):
        """Main metrics collection loop"""
        while self.running:
            try:
                self._collect_service_health()
                self._collect_system_metrics()
                time.sleep(interval)
            except Exception as e:
                logger.error(f"Error in metrics collection: {str(e)}")
                time.sleep(interval)
    
    def _collect_service_health(self):
        """Collect service health metrics"""
        for service_name, config in self.services.items():
            if not config.enabled:
                continue
            
            try:
                start_time = time.time()
                response = requests.get(
                    f"{config.url}{config.health_endpoint}", 
                    timeout=5
                )
                response_time = time.time() - start_time
                
                # Service is up if we get any response
                self.service_up.labels(service=service_name).set(1)
                self.service_response_time.labels(service=service_name).set(response_time)
                
            except Exception as e:
                logger.warning(f"Health check failed for {service_name}: {str(e)}")
                self.service_up.labels(service=service_name).set(0)
                self.service_response_time.labels(service=service_name).set(0)
    
    def _collect_system_metrics(self):
        """Collect system resource metrics"""
        try:
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            self.cpu_usage_percent.labels(service='system').set(cpu_percent)
            
            # Memory usage
            memory = psutil.virtual_memory()
            self.memory_usage_bytes.labels(service='system').set(memory.used)
            
            # Disk usage
            for disk in psutil.disk_partitions():
                try:
                    usage = psutil.disk_usage(disk.mountpoint)
                    usage_percent = (usage.used / usage.total) * 100
                    self.disk_usage_percent.labels(
                        service='system', mount_point=disk.mountpoint
                    ).set(usage_percent)
                except (PermissionError, OSError):
                    continue
                    
        except Exception as e:
            logger.error(f"Error collecting system metrics: {str(e)}")

# Global metrics exporter instance
_metrics_exporter = None

def get_metrics_exporter() -> MetricsExporter:
    """Get singleton metrics exporter instance"""
    global _metrics_exporter
    if _metrics_exporter is None:
        _metrics_exporter = MetricsExporter()
    return _metrics_exporter

def start_metrics_server(port: int = 9090):
    """Start Prometheus metrics server"""
    exporter = get_metrics_exporter()
    exporter.start_collection()
    start_http_server(port, registry=exporter.registry)
    logger.info(f"Metrics server started on port {port}")
    return exporter

if __name__ == "__main__":
    import os
    import signal
    import sys
    
    def signal_handler(sig, frame):
        logger.info("Shutting down metrics exporter...")
        exporter = get_metrics_exporter()
        exporter.stop_collection()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Start metrics server
    port = int(os.getenv("METRICS_PORT", "9090"))
    collection_interval = int(os.getenv("COLLECTION_INTERVAL", "30"))
    
    logger.info(f"Starting metrics exporter on port {port}")
    exporter = start_metrics_server(port)
    
    # Keep the main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
        exporter.stop_collection()
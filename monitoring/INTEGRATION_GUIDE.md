# Monitoring Integration Guide

This guide explains how to integrate Prometheus metrics into your AI Platform services.

## 🔧 Service Integration

### FastAPI Services

For FastAPI services, add the monitoring middleware:

```python
# main.py
from fastapi import FastAPI
from monitoring.service_metrics import PrometheusMiddleware, metrics_endpoint

app = FastAPI()

# Add Prometheus middleware
app.add_middleware(PrometheusMiddleware, service_name="my-service")

# Add metrics endpoint
app.get("/metrics")(metrics_endpoint())

# Your routes here...
```

### Model Inference Services

For model inference services, integrate model-specific metrics:

```python
# inference_service.py
from monitoring.service_metrics import get_model_metrics
import time

class InferenceService:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.metrics = get_model_metrics(model_name)
    
    async def predict(self, data, model_version: str):
        start_time = time.time()
        
        try:
            # Check cache first
            cached_result = self.get_from_cache(data)
            if cached_result:
                self.metrics.record_cache_hit()
                return cached_result
            
            self.metrics.record_cache_miss()
            
            # Make prediction
            result = await self.model.predict(data)
            
            # Record successful inference
            duration = time.time() - start_time
            self.metrics.record_inference(model_version, duration, success=True)
            
            return result
            
        except Exception as e:
            # Record failed inference
            duration = time.time() - start_time
            self.metrics.record_inference(model_version, duration, success=False)
            raise
```

### Recommendation Service

For recommendation services, track business metrics:

```python
# recommendation_service.py
from monitoring.service_metrics import business_metrics

class RecommendationService:
    async def get_recommendations(self, user_id: str, algorithm: str):
        try:
            recommendations = await self.generate_recommendations(user_id, algorithm)
            
            # Record successful recommendation request
            business_metrics.record_recommendation_request(algorithm, success=True)
            
            return recommendations
            
        except Exception as e:
            # Record failed recommendation request
            business_metrics.record_recommendation_request(algorithm, success=False)
            raise
    
    async def record_click(self, recommendation_id: str, algorithm: str):
        # Update click-through rate
        ctr = await self.calculate_ctr(algorithm)
        business_metrics.update_click_through_rate(algorithm, ctr)
    
    async def update_accuracy_metrics(self):
        # Periodically update accuracy metrics
        for algorithm in self.algorithms:
            accuracy = await self.calculate_accuracy(algorithm)
            business_metrics.update_recommendation_accuracy(algorithm, accuracy)
```

### Search Service

For search services, track search performance:

```python
# search_service.py
from monitoring.service_metrics import business_metrics, timed_operation

class SearchService:
    @timed_operation("search_query", {"search_type": "vector"})
    async def vector_search(self, query: str):
        try:
            results = await self.perform_vector_search(query)
            
            # Record successful search
            business_metrics.record_search_request("vector", success=True)
            
            return results
            
        except Exception as e:
            # Record failed search
            business_metrics.record_search_request("vector", success=False)
            raise
    
    @timed_operation("search_query", {"search_type": "text"})
    async def text_search(self, query: str):
        try:
            results = await self.perform_text_search(query)
            
            # Record successful search
            business_metrics.record_search_request("text", success=True)
            
            return results
            
        except Exception as e:
            # Record failed search
            business_metrics.record_search_request("text", success=False)
            raise
```

### Content Upload Service

For content upload services:

```python
# upload_service.py
from monitoring.service_metrics import business_metrics

class UploadService:
    async def upload_content(self, content_type: str, content_data: bytes):
        try:
            # Process upload
            content_id = await self.process_upload(content_data)
            
            # Record successful upload
            business_metrics.record_content_upload(content_type, success=True)
            
            return content_id
            
        except Exception as e:
            # Record failed upload
            business_metrics.record_content_upload(content_type, success=False)
            raise
```

## 🔄 Event Streaming Integration

### Kafka Producer Integration

Integrate metrics into Kafka producers:

```python
# kafka_producer.py
from monitoring.metrics_exporter import get_metrics_exporter

class EventProducer:
    def __init__(self):
        self.metrics = get_metrics_exporter()
    
    def publish_event(self, topic: str, event_data: dict):
        try:
            # Publish to Kafka
            self.producer.send(topic, event_data)
            
            # Record metrics
            self.metrics.record_kafka_message_produced(topic, "event-producer")
            
        except Exception as e:
            logger.error(f"Failed to publish event: {e}")
            raise
```

### Kafka Consumer Integration

Integrate metrics into Kafka consumers:

```python
# kafka_consumer.py
from monitoring.metrics_exporter import get_metrics_exporter
import time

class EventConsumer:
    def __init__(self, consumer_group: str):
        self.consumer_group = consumer_group
        self.metrics = get_metrics_exporter()
    
    async def process_message(self, message):
        start_time = time.time()
        
        try:
            # Process the message
            await self.handle_event(message.value)
            
            # Record metrics
            duration = time.time() - start_time
            self.metrics.record_kafka_message_consumed(
                message.topic, self.consumer_group
            )
            self.metrics.record_event_processing(
                message.value.get('event_type', 'unknown'),
                'event-processor',
                duration
            )
            
        except Exception as e:
            logger.error(f"Failed to process message: {e}")
            raise
```

## 🎯 Custom Metrics

### Creating Custom Metrics

For service-specific metrics:

```python
from prometheus_client import Counter, Histogram, Gauge

# Custom counter
custom_operations = Counter(
    'custom_operations_total',
    'Total custom operations',
    ['operation_type', 'status']
)

# Custom histogram
custom_duration = Histogram(
    'custom_operation_duration_seconds',
    'Custom operation duration',
    ['operation_type']
)

# Custom gauge
custom_queue_size = Gauge(
    'custom_queue_size',
    'Current queue size',
    ['queue_name']
)

# Usage
def perform_custom_operation(operation_type: str):
    with custom_duration.labels(operation_type=operation_type).time():
        try:
            # Your operation here
            result = do_operation()
            
            custom_operations.labels(
                operation_type=operation_type,
                status='success'
            ).inc()
            
            return result
            
        except Exception as e:
            custom_operations.labels(
                operation_type=operation_type,
                status='error'
            ).inc()
            raise
```

### Decorators for Easy Integration

Use decorators for automatic metrics collection:

```python
from monitoring.service_metrics import timed_operation, count_operations

@timed_operation("database_query", {"table": "users"})
@count_operations("database_query", {"table": "users"})
async def get_user_by_id(user_id: str):
    # Database query logic
    return await db.get_user(user_id)

@timed_operation("ml_inference", {"model": "recommendation"})
@count_operations("ml_inference", {"model": "recommendation"})
async def generate_recommendations(user_id: str):
    # ML inference logic
    return await model.predict(user_id)
```

## 📊 Health Checks

### Service Health Endpoints

Implement health check endpoints:

```python
from fastapi import FastAPI, HTTPException
from monitoring.service_metrics import get_metrics_exporter

app = FastAPI()

@app.get("/health")
async def health_check():
    """Health check endpoint for monitoring"""
    try:
        # Check database connectivity
        await db.execute("SELECT 1")
        
        # Check external service connectivity
        await external_service.ping()
        
        # Check model availability
        if not model.is_loaded():
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "service": "my-service",
            "version": "1.0.0"
        }
        
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Service unhealthy: {str(e)}"
        )

@app.get("/ready")
async def readiness_check():
    """Readiness check for Kubernetes"""
    # Check if service is ready to accept traffic
    if not service.is_ready():
        raise HTTPException(status_code=503, detail="Service not ready")
    
    return {"status": "ready"}
```

## 🚨 Alert Integration

### Custom Alert Rules

Add custom alert rules to `alert_rules.yml`:

```yaml
groups:
  - name: custom_service_alerts
    rules:
      - alert: CustomServiceDown
        expr: custom_service_up == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Custom service is down"
          description: "Custom service has been down for more than 1 minute"
      
      - alert: HighCustomOperationLatency
        expr: histogram_quantile(0.95, rate(custom_operation_duration_seconds_bucket[5m])) > 2
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High custom operation latency"
          description: "95th percentile latency is {{ $value }}s"
```

## 🔍 Debugging and Testing

### Testing Metrics

Test your metrics integration:

```python
import pytest
from prometheus_client import REGISTRY
from monitoring.service_metrics import business_metrics

def test_metrics_recording():
    # Clear metrics
    REGISTRY._collector_to_names.clear()
    REGISTRY._names_to_collectors.clear()
    
    # Record some metrics
    business_metrics.record_user_session("web")
    business_metrics.record_content_upload("image", success=True)
    
    # Verify metrics were recorded
    from prometheus_client import generate_latest
    metrics_output = generate_latest().decode('utf-8')
    
    assert 'user_sessions_total{session_type="web"} 1.0' in metrics_output
    assert 'content_uploads_total{content_type="image",status="success"} 1.0' in metrics_output
```

### Local Testing

Test metrics locally:

```bash
# Start your service with metrics
python main.py

# Check metrics endpoint
curl http://localhost:8000/metrics

# Start monitoring stack
./monitoring/setup_monitoring.sh

# View metrics in Grafana
open http://localhost:3000
```

## 📈 Best Practices

1. **Metric Naming**: Use consistent naming conventions
   - `service_operation_unit_total` for counters
   - `service_operation_duration_seconds` for histograms
   - `service_current_state` for gauges

2. **Label Usage**: Keep labels low-cardinality
   - Avoid user IDs or request IDs as labels
   - Use meaningful, finite label values

3. **Performance**: Minimize metrics overhead
   - Use sampling for high-frequency operations
   - Batch metric updates when possible

4. **Documentation**: Document custom metrics
   - Include metric purpose and usage
   - Provide example queries

5. **Testing**: Test metrics in development
   - Verify metrics are recorded correctly
   - Test alert conditions

This integration guide provides comprehensive examples for adding monitoring to all AI Platform services. Follow these patterns to ensure consistent and effective observability across your system.
# Model Deployment System

A comprehensive system for deploying ML models from MLflow registry as FastAPI inference services with versioned APIs and rolling updates.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   MLflow        │───►│  Model Loader   │───►│ Inference API   │
│   Registry      │    │   (Caching)     │    │  (FastAPI)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Model Versions │    │  Thread-Safe    │    │  Versioned APIs │
│  • Production   │    │  Cache (LRU)    │    │  • /v1/predict  │
│  • Staging      │    │  • TTL Support  │    │  • /v2/predict  │
│  • Archived     │    │  • Statistics   │    │  • Health Checks│
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Features

### Model Management
- **MLflow Integration**: Load models directly from MLflow registry
- **Version Control**: Support for specific versions, stages, and aliases
- **Caching**: Thread-safe LRU cache with TTL for optimal performance
- **Hot Reloading**: Update models without service restart

### Inference Service
- **FastAPI**: High-performance async API with automatic documentation
- **Batch Processing**: Support for single and batch predictions
- **Versioned APIs**: Multiple API versions for backward compatibility
- **Health Monitoring**: Comprehensive health checks and metrics

### Deployment
- **Docker Containers**: Production-ready containerization
- **Kubernetes**: Complete K8s manifests with HPA and monitoring
- **Rolling Updates**: Zero-downtime model updates
- **Load Balancing**: Nginx-based load balancing with rate limiting

## 🛠️ Quick Start

### Prerequisites
- Docker and Docker Compose
- MLflow server running
- Kubernetes cluster (for K8s deployment)

### 1. Local Development
```bash
cd services/model-deployment

# Build and start services
docker-compose up -d

# Test the deployment
python test_deployment.py
```

### 2. Kubernetes Deployment
```bash
# Create namespace and resources
kubectl apply -f kubernetes/namespace.yaml
kubectl apply -f kubernetes/configmap.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/ingress.yaml

# Check deployment status
kubectl get pods -n model-serving
```

## 📊 API Endpoints

### Inference Endpoints
```bash
# Health check
GET /health

# Model information
GET /model/info

# Single prediction
POST /predict
{
  "data": [[1.0, 2.0, 3.0]],
  "features": ["f1", "f2", "f3"],
  "model_version": "1",
  "return_probabilities": false
}

# Batch prediction
POST /predict/batch
{
  "requests": [
    {"data": [[1.0, 2.0, 3.0]]},
    {"data": [[4.0, 5.0, 6.0]]}
  ]
}

# Versioned APIs
POST /v1/predict  # Version 1 API
POST /v2/predict  # Version 2 API
```

### Management Endpoints
```bash
# List models
GET /models

# Get model versions
GET /models/{model_name}/versions

# Reload model
POST /model/reload?version=2

# Cache operations
GET /cache/stats
POST /cache/clear
```

## 🔧 Configuration

### Environment Variables
```bash
# Model configuration
MODEL_NAME=recommendation_classifier
MODEL_VERSION=1
MODEL_STAGE=Production

# MLflow configuration
MLFLOW_TRACKING_URI=http://mlflow:5000

# Service configuration
PORT=8000
LOG_LEVEL=INFO
CACHE_SIZE=10
CACHE_TTL=3600
```

### Docker Compose
The system includes:
- **Model Inference Service**: Main FastAPI application
- **Deployment API**: Management interface for deployments
- **Load Balancer**: Nginx with rate limiting and SSL
- **Monitoring**: Prometheus and Grafana for metrics

### Kubernetes Configuration
Complete K8s setup with:
- **Namespace**: Isolated environment with resource quotas
- **Deployment**: HPA-enabled pods with health checks
- **Service**: ClusterIP service for internal communication
- **Ingress**: External access with SSL and rate limiting
- **ConfigMap/Secret**: Configuration and credentials management

## 🔄 Rolling Updates

### Automatic Rolling Updates
```python
from deployment_manager import DeploymentManager, DeploymentConfig

manager = DeploymentManager()

# Deploy new version
config = DeploymentConfig(
    model_name="my_model",
    model_version="2",
    replicas=3
)

# Perform rolling update
manager.rolling_update("my_model", "2", config)
```

### Manual Updates via API
```bash
# Deploy new model
curl -X POST http://localhost:8001/deploy \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "my_model",
    "model_version": "2",
    "replicas": 3
  }'

# Rolling update
curl -X POST http://localhost:8001/rolling-update \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "my_model",
    "new_version": "2"
  }'
```

## 📈 Monitoring

### Metrics Available
- **Request Metrics**: Count, latency, error rates
- **Model Metrics**: Load time, cache hit rate, prediction count
- **System Metrics**: CPU, memory, disk usage
- **Business Metrics**: Model accuracy, drift detection

### Grafana Dashboards
Pre-configured dashboards for:
- Service health and performance
- Model prediction metrics
- Infrastructure monitoring
- Error tracking and alerting

## 🧪 Testing

### Unit Tests
```bash
# Run all tests
pytest test_deployment.py -v

# Run specific test
pytest test_deployment.py::TestModelDeployment::test_prediction_single -v
```

### Load Testing
```bash
# Simple load test
python test_deployment.py

# Advanced load testing with locust
pip install locust
locust -f load_test.py --host=http://localhost:8000
```

## 🔒 Security

### Production Considerations
- **Authentication**: JWT tokens for API access
- **Rate Limiting**: Nginx-based request throttling
- **SSL/TLS**: HTTPS encryption for all endpoints
- **Network Policies**: Kubernetes network isolation
- **Resource Limits**: CPU and memory constraints
- **Input Validation**: Comprehensive request validation

### Best Practices
- Use non-root containers
- Implement proper logging and monitoring
- Regular security updates
- Secrets management with K8s secrets
- Network segmentation

This deployment system provides a production-ready platform for serving ML models with high availability, scalability, and maintainability.
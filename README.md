# AI Personal Assistant Platform

A production-grade multimodal AI platform that combines machine learning, recommendation systems, and vector search capabilities.

## Architecture Overview

```
User → Web UI → API Gateway → FastAPI Microservices
├─ Recommendation Service
├─ Multimodal Service  
├─ LLM Service
├─ Search Service
↓ Vector Database (FAISS)
↓ Feature Store
↓ ML Training Pipelines
↓ Model Registry (MLflow)
```

## Features

- **Multimodal AI Engine**: Process text, images, audio, and video
- **Recommendation System**: Two-stage collaborative filtering and ranking
- **Vector Search**: Semantic search using FAISS embeddings
- **ML Training Pipeline**: Automated training with Airflow
- **Model Registry**: Version control with MLflow
- **Real-time Processing**: Kafka streaming for events
- **Monitoring**: Prometheus + Grafana dashboards

## Tech Stack

- **Backend**: Python, FastAPI, PostgreSQL, Redis
- **ML**: PyTorch, HuggingFace, OpenCV, Whisper, CLIP
- **Vector DB**: FAISS
- **MLOps**: MLflow, Airflow, Docker, Kubernetes
- **Frontend**: React, Next.js
- **Monitoring**: Prometheus, Grafana

## Quick Start

```bash
# Clone and setup
git clone <repo>
cd ai-assistant-platform

# Start with Docker Compose
docker-compose up -d

# Access services
- Web UI: http://localhost:3000
- API Docs: http://localhost:8000/docs
- MLflow: http://localhost:5000
```

## Project Structure

```
ai-assistant-platform/
├── services/              # Microservices
├── ml-pipelines/         # Training pipelines
├── ml-platform/          # MLOps infrastructure
├── infrastructure/       # Docker/K8s configs
├── frontend/            # React dashboard
├── data/               # Sample datasets
└── scripts/            # Utility scripts
```

See individual service READMEs for detailed setup instructions.

## Detailed Setup Instructions

### Prerequisites

- Docker and Docker Compose
- Python 3.11+
- Node.js 18+
- 8GB+ RAM recommended

### Quick Start

1. **Clone and Setup**
```bash
git clone <repository-url>
cd ai-assistant-platform
chmod +x scripts/setup.sh
./scripts/setup.sh
```

2. **Access Services**
- Web Dashboard: http://localhost:3000
- API Gateway: http://localhost:8000/docs
- MLflow UI: http://localhost:5000

### Manual Setup

1. **Start Infrastructure**
```bash
docker-compose up -d postgres redis kafka zookeeper mlflow
```

2. **Build and Start Services**
```bash
docker-compose up -d --build
```

3. **Create Sample Data**
```bash
python data/sample_data.py
```

4. **Train Models**
```bash
chmod +x scripts/train_models.sh
./scripts/train_models.sh
```

## Service Architecture

### Core Services

1. **API Gateway** (Port 8000)
   - Unified entry point
   - Request routing
   - Authentication
   - Rate limiting

2. **Multimodal Service** (Port 8001)
   - Image processing (CLIP, BLIP)
   - Audio transcription (Whisper)
   - Video analysis
   - Text processing

3. **Recommendation Service** (Port 8002)
   - Collaborative filtering
   - Content-based filtering
   - Hybrid recommendations
   - Real-time inference

4. **Search Service** (Port 8003)
   - Vector search (FAISS)
   - Text search
   - Hybrid search
   - Semantic similarity

5. **LLM Service** (Port 8004)
   - Chat interface
   - Question answering
   - Text summarization
   - Context-aware responses

### Infrastructure

- **PostgreSQL**: Primary database
- **Redis**: Caching and sessions
- **Kafka**: Event streaming
- **MLflow**: Model registry and tracking
- **FAISS**: Vector similarity search

## API Usage Examples

### Upload and Process Content
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@image.jpg" \
  -F "task=analyze" \
  -F "user_id=1"
```

### Search Content
```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "limit": 10}'
```

### Get Recommendations
```bash
curl -X POST "http://localhost:8000/recommend" \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "limit": 5}'
```

### Chat with AI
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "What is machine learning?", "user_id": 1}'
```

## Development

### Adding New Models

1. Create model in appropriate service
2. Update model registry in MLflow
3. Add training pipeline
4. Update API endpoints

### Extending Services

1. Add new processors to multimodal service
2. Implement new recommendation algorithms
3. Add search capabilities
4. Extend LLM functionality

### Monitoring

- Service health: `http://localhost:8000/health`
- MLflow experiments: `http://localhost:5000`
- Service metrics: `http://localhost:8000/services/status`

## Production Deployment

### Kubernetes

```bash
kubectl apply -f infrastructure/kubernetes/
```

### Environment Variables

```bash
# Database
DATABASE_URL=postgresql://user:pass@host:5432/db
REDIS_URL=redis://host:6379

# Services
MULTIMODAL_SERVICE_URL=http://multimodal:8000
RECOMMENDATION_SERVICE_URL=http://recommendation:8000
SEARCH_SERVICE_URL=http://search:8000
LLM_SERVICE_URL=http://llm:8000

# MLflow
MLFLOW_TRACKING_URI=http://mlflow:5000
```

### Scaling

- Horizontal scaling via replicas
- Load balancing with nginx
- Database read replicas
- Redis clustering
- Model serving optimization

## Troubleshooting

### Common Issues

1. **Services not starting**: Check Docker resources
2. **Database connection**: Verify PostgreSQL is running
3. **Model loading**: Ensure sufficient memory
4. **Search index**: Rebuild with `/index/rebuild`

### Logs

```bash
# View all logs
docker-compose logs -f

# Service-specific logs
docker-compose logs -f multimodal-service
docker-compose logs -f recommendation-service
```

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests
4. Submit pull request

## License

MIT License - see LICENSE file for details.
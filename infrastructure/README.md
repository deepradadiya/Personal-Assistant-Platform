# AI Platform Infrastructure

Complete infrastructure setup for the AI Personal Assistant Platform with Docker, Kubernetes, and deployment automation.

## 📁 Structure

```
infrastructure/
├── kubernetes/           # Kubernetes manifests
│   ├── 00-namespace.yaml
│   ├── 01-configmap.yaml
│   ├── 02-secrets.yaml
│   ├── 03-persistent-volumes.yaml
│   ├── 04-postgres-deployment.yaml
│   └── 05-core-services.yaml
├── init-scripts/        # Database initialization scripts
└── README.md           # This file
```

## 🚀 Quick Start

### Local Development (Docker Compose)

```bash
# 1. Copy environment file
cp .env.example .env

# 2. Update .env with your configuration

# 3. Deploy locally
./scripts/deploy-local.sh

# 4. Initialize infrastructure
./scripts/init-infrastructure.sh
```

### Production (Kubernetes)

```bash
# 1. Build Docker images
./scripts/build-images.sh

# 2. Push to registry
docker push ai-platform/[service-name]:latest

# 3. Update secrets in kubernetes/02-secrets.yaml

# 4. Deploy to Kubernetes
./scripts/deploy-kubernetes.sh
```

## 📊 Services

- API Gateway (Port 8000)
- Multimodal Service (Port 8001)
- Recommendation Service (Port 8002)
- Search Service (Port 8003)
- LLM Service (Port 8004)
- Model Inference (Port 8005)
- Frontend (Port 3000)
- Grafana (Port 3001)
- Prometheus (Port 9090)
- MLflow (Port 5000)

## 🔧 Configuration

See `.env.example` for all configuration options.

## 📚 Documentation

For detailed deployment instructions, see DEPLOYMENT_GUIDE.md
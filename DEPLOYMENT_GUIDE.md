# 🚀 Deployment Guide - AI Personal Assistant Platform

## 📋 Prerequisites

### System Requirements
- Docker 20.10+ and Docker Compose 2.0+
- 8GB+ RAM (16GB recommended)
- 50GB+ disk space
- Linux/macOS/Windows with WSL2

### Required Environment Variables
```bash
# API Keys (Optional but recommended)
export OPENAI_API_KEY="your-openai-api-key"
export HUGGINGFACE_API_KEY="your-huggingface-api-key"

# Security (Change in production)
export JWT_SECRET_KEY="your-super-secret-jwt-key"

# Database (Optional - uses defaults)
export DATABASE_URL="postgresql://admin:password@localhost:5432/ai_platform"
export REDIS_URL="redis://localhost:6379"
```

## 🏃‍♂️ Quick Start

### 1. Clone and Setup
```bash
git clone <repository-url>
cd ai-personal-assistant-platform

# Create required directories
mkdir -p data/uploads data/models data/training
mkdir -p monitoring/grafana/dashboards
```

### 2. Start All Services
```bash
# Start infrastructure services first
docker-compose up -d postgres redis elasticsearch

# Wait for services to be healthy (30-60 seconds)
docker-compose ps

# Start application services
docker-compose up -d

# Check all services are running
docker-compose ps
```

### 3. Verify Deployment
```bash
# Check API Gateway health
curl http://localhost:8000/health

# Check individual services
curl http://localhost:8001/health  # Multimodal
curl http://localhost:8002/health  # Recommendation
curl http://localhost:8003/health  # Search
curl http://localhost:8004/health  # LLM
```

## 🔧 Service Configuration

### API Gateway (Port 8000)
- Main entry point for all requests
- Handles authentication and routing
- Access docs: http://localhost:8000/docs

### Multimodal Service (Port 8001)
- Processes images, audio, video, documents
- Upload endpoint: http://localhost:8001/upload-and-process
- Access docs: http://localhost:8001/docs

### Recommendation Service (Port 8002)
- Provides personalized recommendations
- Real-time event processing
- Access docs: http://localhost:8002/docs

### Search Service (Port 8003)
- Semantic and text search
- Vector similarity search
- Access docs: http://localhost:8003/docs

### LLM Service (Port 8004)
- Chat and Q&A functionality
- Text summarization
- Access docs: http://localhost:8004/docs

## 📊 Monitoring & Observability

### Prometheus (Port 9090)
- Metrics collection and monitoring
- Access: http://localhost:9090

### Grafana (Port 3001)
- Visualization dashboards
- Access: http://localhost:3001
- Login: admin/admin

### MLflow (Port 5000)
- Model tracking and versioning
- Access: http://localhost:5000

## 🧪 Testing the Platform

### 1. Authentication Test
```bash
# Register a user
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"username": "testuser", "email": "test@example.com", "password": "password123"}'

# Login and get token
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "demo", "password": "password"}'
```

### 2. Upload and Process Content
```bash
# Upload an image for processing
curl -X POST http://localhost:8000/upload \
  -F "file=@path/to/your/image.jpg" \
  -F "task=analyze" \
  -F "user_id=1"
```

### 3. Search Test
```bash
# Search for content
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "machine learning", "limit": 5}'
```

### 4. Chat Test
```bash
# Send a chat message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is artificial intelligence?", "user_id": 1}'
```

### 5. Recommendations Test
```bash
# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "limit": 5}'
```

## 🔧 Troubleshooting

### Common Issues

#### Services Not Starting
```bash
# Check logs
docker-compose logs <service-name>

# Restart specific service
docker-compose restart <service-name>

# Rebuild and restart
docker-compose up -d --build <service-name>
```

#### Database Connection Issues
```bash
# Check PostgreSQL status
docker-compose exec postgres pg_isready -U admin -d ai_platform

# Reset database
docker-compose down -v
docker-compose up -d postgres
```

#### Memory Issues
```bash
# Check resource usage
docker stats

# Increase Docker memory limit (Docker Desktop)
# Settings > Resources > Memory > 8GB+
```

#### Port Conflicts
```bash
# Check port usage
netstat -tulpn | grep :8000

# Stop conflicting services
sudo systemctl stop <service-name>
```

### Health Check Commands
```bash
# Check all service health
curl -s http://localhost:8000/services/status | jq

# Individual service health
for port in 8000 8001 8002 8003 8004; do
  echo "Port $port: $(curl -s http://localhost:$port/health | jq -r .status)"
done
```

## 🏭 Production Deployment

### Environment Setup
```bash
# Production environment variables
export ENVIRONMENT=production
export LOG_LEVEL=WARNING
export JWT_SECRET_KEY="$(openssl rand -base64 32)"

# Database configuration
export DATABASE_URL="postgresql://user:pass@prod-db:5432/ai_platform"
export REDIS_URL="redis://prod-redis:6379"

# API Keys
export OPENAI_API_KEY="your-production-openai-key"
export HUGGINGFACE_API_KEY="your-production-hf-key"
```

### Security Hardening
```bash
# Update default passwords
# Change JWT secret key
# Configure HTTPS/TLS
# Set up firewall rules
# Enable audit logging
```

### Scaling Configuration
```bash
# Scale specific services
docker-compose up -d --scale recommendation-service=3
docker-compose up -d --scale search-service=2

# Use external load balancer for production
# Configure auto-scaling policies
# Set up health checks
```

## 📈 Performance Optimization

### Database Optimization
```sql
-- Create indexes for better performance
CREATE INDEX idx_content_user_id ON content(user_id);
CREATE INDEX idx_interactions_user_content ON user_interactions(user_id, content_id);
CREATE INDEX idx_content_created_at ON content(created_at);
```

### Caching Configuration
```bash
# Redis memory optimization
echo "maxmemory 2gb" >> redis.conf
echo "maxmemory-policy allkeys-lru" >> redis.conf
```

### Service Tuning
```bash
# Increase worker processes
export WORKERS=4
export MAX_REQUESTS=1000
export TIMEOUT=30
```

## 🔄 Maintenance

### Regular Tasks
```bash
# Update containers
docker-compose pull
docker-compose up -d

# Clean up unused resources
docker system prune -f

# Backup database
docker-compose exec postgres pg_dump -U admin ai_platform > backup.sql

# Monitor logs
docker-compose logs -f --tail=100
```

### Model Updates
```bash
# Update ML models
docker-compose exec recommendation-service python -c "
from models.advanced_recommender import AdvancedRecommendationEngine
# Update model logic here
"
```

## 📞 Support

### Log Locations
- Application logs: `docker-compose logs <service>`
- Database logs: `docker-compose logs postgres`
- System metrics: http://localhost:9090

### Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
docker-compose up -d

# Access service containers
docker-compose exec api-gateway bash
```

---

**Deployment Status**: Production Ready ✅  
**Last Updated**: March 16, 2026  
**Support**: Check logs and monitoring dashboards
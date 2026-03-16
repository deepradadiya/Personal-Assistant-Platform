# AI Platform Monitoring and Observability

Comprehensive monitoring and observability solution for the AI Platform using Prometheus, Grafana, and custom metrics exporters.

## 🏗️ Architecture

The monitoring stack consists of:

- **Prometheus**: Metrics collection and storage
- **Grafana**: Visualization and dashboards
- **AlertManager**: Alert management and notifications
- **Custom Metrics Exporter**: Application-specific metrics
- **Node Exporter**: System metrics
- **cAdvisor**: Container metrics
- **Kafka Exporter**: Kafka metrics
- **PostgreSQL Exporter**: Database metrics

## 📊 Monitored Metrics

### API Performance
- Request rate and latency
- Error rates by service and endpoint
- Response time percentiles
- Active request count

### Model Performance
- Inference latency and throughput
- Model prediction accuracy
- Cache hit/miss rates
- Model version usage

### Recommendation System
- Recommendation accuracy by algorithm
- Click-through rates
- Diversity scores
- Request patterns

### Search Service
- Search latency and results count
- Search type distribution
- Query performance

### System Health
- Service availability
- CPU, memory, and disk usage
- Container resource utilization
- Network metrics

### Business Metrics
- User session counts
- Content upload rates
- Event processing rates
- Model retraining events

### Streaming Metrics
- Kafka message production/consumption
- Event processing latency
- Consumer lag

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- At least 4GB RAM available
- Ports 3000, 9090, 9091, 9093 available

### Setup

1. **Run the setup script:**
   ```bash
   ./monitoring/setup_monitoring.sh
   ```

2. **Access the dashboards:**
   - Grafana: http://localhost:3000 (admin/admin123)
   - Prometheus: http://localhost:9090
   - AlertManager: http://localhost:9093

### Manual Setup

If you prefer manual setup:

```bash
# Create networks
docker network create monitoring
docker network create kafka_network
docker network create postgres_network

# Build metrics exporter
cd monitoring
docker build -f Dockerfile.metrics -t ai-platform/metrics-exporter:latest .

# Start services
docker-compose -f docker-compose.monitoring.yml up -d
```

## 📈 Dashboards

### AI Platform Overview
- Service health status
- API request rates and latency
- Error rates
- System resource usage

### Model Performance
- Model inference latency distribution
- Predictions per second by model
- Cache performance
- Model version usage

### Business Metrics
- User activity trends
- Content upload statistics
- Recommendation performance
- Search analytics

## 🚨 Alerting

### Alert Rules

The system includes pre-configured alerts for:

- **Critical Alerts** (30min repeat):
  - Service down
  - High error rates (>5%)
  - High disk usage (>85%)
  - Model prediction failures (>10%)

- **Warning Alerts** (2h repeat):
  - High response time (>5s)
  - High CPU usage (>80%)
  - Low cache hit rate (<70%)
  - Low recommendation accuracy (<60%)

### Alert Channels

Configure alert notifications in `alertmanager.yml`:

- Email notifications
- Slack integration
- Webhook endpoints
- PagerDuty integration

## 🔧 Configuration

### Service Integration

To integrate metrics into your services:

```python
from monitoring.service_metrics import setup_metrics_server, business_metrics

# FastAPI integration
app = FastAPI()
setup_metrics_server()(app, service_name="my-service")

# Record business metrics
business_metrics.record_user_session("web")
business_metrics.record_content_upload("image", success=True)
```

### Model Metrics

For ML model monitoring:

```python
from monitoring.service_metrics import get_model_metrics

model_metrics = get_model_metrics("recommendation_model")

# Record inference
start_time = time.time()
# ... model inference ...
duration = time.time() - start_time
model_metrics.record_inference("v1.2", duration, success=True)
```

### Custom Metrics

Add custom metrics using decorators:

```python
from monitoring.service_metrics import timed_operation, count_operations

@timed_operation("database_query", {"table": "users"})
@count_operations("database_query", {"table": "users"})
async def get_user(user_id: str):
    # Your code here
    pass
```

## 🔍 Troubleshooting

### Common Issues

1. **Grafana not starting:**
   ```bash
   # Check permissions
   sudo chown -R 472:472 monitoring/data/grafana
   ```

2. **Prometheus targets down:**
   ```bash
   # Check service connectivity
   docker network ls
   docker network inspect monitoring
   ```

3. **Metrics not appearing:**
   ```bash
   # Verify metrics endpoint
   curl http://localhost:9091/metrics
   ```

### Logs

View service logs:
```bash
# All services
docker-compose -f monitoring/docker-compose.monitoring.yml logs

# Specific service
docker-compose -f monitoring/docker-compose.monitoring.yml logs prometheus
docker-compose -f monitoring/docker-compose.monitoring.yml logs grafana
```

## 📊 Metrics Reference

### HTTP Metrics
- `http_requests_total`: Total HTTP requests
- `http_request_duration_seconds`: Request duration histogram
- `http_requests_active`: Active requests gauge

### Model Metrics
- `model_inference_duration_seconds`: Inference time histogram
- `model_predictions_total`: Total predictions counter
- `model_cache_hits_total`: Cache hits counter
- `model_cache_misses_total`: Cache misses counter

### Business Metrics
- `user_sessions_total`: User sessions counter
- `content_uploads_total`: Content uploads counter
- `recommendation_accuracy`: Accuracy gauge
- `recommendation_click_through_rate`: CTR gauge

### System Metrics
- `cpu_usage_percent`: CPU usage percentage
- `memory_usage_bytes`: Memory usage in bytes
- `disk_usage_percent`: Disk usage percentage
- `service_up`: Service availability (1=up, 0=down)

## 🔄 Maintenance

### Data Retention

Prometheus retains data for 30 days by default. To modify:

```yaml
# In docker-compose.monitoring.yml
command:
  - '--storage.tsdb.retention.time=90d'  # 90 days
```

### Backup

Backup Grafana dashboards and Prometheus data:

```bash
# Backup Grafana
docker exec grafana grafana-cli admin export-dashboard > backup.json

# Backup Prometheus data
docker cp prometheus:/prometheus ./prometheus-backup
```

### Updates

Update monitoring stack:

```bash
cd monitoring
docker-compose -f docker-compose.monitoring.yml pull
docker-compose -f docker-compose.monitoring.yml up -d
```

## 🤝 Contributing

To add new metrics or dashboards:

1. Add metrics to `metrics_exporter.py`
2. Create Grafana dashboard JSON
3. Update alert rules if needed
4. Test with the monitoring stack

## 📚 Resources

- [Prometheus Documentation](https://prometheus.io/docs/)
- [Grafana Documentation](https://grafana.com/docs/)
- [AlertManager Documentation](https://prometheus.io/docs/alerting/latest/alertmanager/)
- [Prometheus Client Libraries](https://prometheus.io/docs/instrumenting/clientlibs/)

## 🆘 Support

For issues and questions:

1. Check the troubleshooting section
2. Review service logs
3. Verify network connectivity
4. Check resource availability

The monitoring system provides comprehensive observability for the AI Platform, enabling proactive monitoring, alerting, and performance optimization.
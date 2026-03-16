# Kafka Data Streaming System

A comprehensive event streaming system using Apache Kafka for real-time data processing and model retraining.

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   API Gateway   │───►│     Kafka       │───►│   Consumers     │
│   (Producer)    │    │   (Topics)      │    │  (Processors)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Event Types:   │    │  Topics:        │    │  Storage:       │
│  • User Activity│    │  • user_activity│    │  • PostgreSQL   │
│  • Rec. Clicks  │    │  • rec_clicks   │    │  • Event Store  │
│  • Content Upload│   │  • content_upload│   │  • Model Data   │
│  • Search Events│    │  • search_events│    │                 │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 🚀 Features

### Event Capture
- **User Activity**: Page views, interactions, sessions
- **Recommendation Clicks**: Click-through tracking with position and context
- **Content Uploads**: New content with metadata and analysis triggers
- **Search Events**: Query tracking and intent analysis

### Real-time Processing
- **Kafka Streaming**: High-throughput event processing
- **Event Store**: PostgreSQL-based persistent storage
- **Batch Processing**: Efficient bulk operations
- **Model Updates**: Real-time recommendation model updates

### Integration
- **API Gateway**: Automatic event capture via middleware
- **Recommendation System**: Consumer integration for model retraining
- **Monitoring**: Health checks and metrics dashboard
## 🛠️ Quick Start

### Prerequisites
- Docker and Docker Compose
- Python 3.9+
- 4GB+ RAM recommended

### 1. Setup Streaming System
```bash
cd services/streaming

# Make setup script executable
chmod +x setup.sh

# Run setup (creates Kafka, topics, and services)
./setup.sh
```

### 2. Test the System
```bash
# Run comprehensive tests
python3 test_streaming.py

# Test individual components
python3 kafka_admin.py  # Setup topics
python3 monitoring.py   # Start monitoring server
```

### 3. Integration with Existing Services
The streaming system integrates automatically with your existing services through middleware.

## 📊 Kafka Topics

| Topic | Partitions | Retention | Description |
|-------|------------|-----------|-------------|
| `user_activity` | 6 | 7 days | User interactions and page views |
| `recommendation_clicks` | 3 | 30 days | Recommendation feedback |
| `content_uploads` | 3 | 30 days | New content and metadata |
| `search_events` | 3 | 7 days | Search queries and results |
| `model_training_triggers` | 1 | 1 day | ML model retraining signals |

## 🔧 Configuration

### Environment Variables
```bash
# Kafka Configuration
KAFKA_BOOTSTRAP_SERVERS=kafka:9092

# Database Configuration  
DATABASE_URL=postgresql://postgres:postgres@postgres-events:5432/events

# Producer Configuration
KAFKA_COMPRESSION_TYPE=gzip
KAFKA_BATCH_SIZE=16384
```

### Topic Configuration
Topics are automatically created with optimal settings:
- Compression: gzip
- Replication factor: 1 (increase for production)
- Cleanup policy: delete (time-based retention)

## 📈 Event Schemas

### User Activity Event
```json
{
  "event_id": "uuid",
  "event_type": "user_activity", 
  "user_id": "string",
  "session_id": "string",
  "activity_type": "page_view|item_interaction|search|content_view",
  "details": {
    "page_url": "string",
    "duration_seconds": "number",
    "item_id": "string"
  },
  "timestamp": "ISO8601",
  "metadata": {}
}
```

### Recommendation Click Event
```json
{
  "event_id": "uuid",
  "event_type": "recommendation_click",
  "user_id": "string", 
  "recommendation_id": "string",
  "item_id": "string",
  "position": "number",
  "context": {
    "algorithm": "string",
    "page_url": "string",
    "recommendation_type": "string"
  },
  "timestamp": "ISO8601"
}
```
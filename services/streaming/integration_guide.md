# Kafka Streaming Integration Guide

This guide shows how to integrate the Kafka streaming system with your existing services.

## 🔧 API Gateway Integration

The API Gateway automatically captures events through middleware. Events are published to Kafka topics for processing.

### Middleware Configuration

The streaming middleware is already integrated in `services/api-gateway/middleware.py`:

```python
# Event streaming middleware automatically captures:
# - User activity (page views, API calls)
# - Recommendation clicks
# - Content uploads
# - Search events
```

### Required Headers

Include these headers in your API requests for proper event tracking:

```bash
X-User-ID: user_123
X-Session-ID: session_456
```

## 📊 Recommendation Service Integration

The recommendation service consumes events to update models in real-time.

### Consumer Integration

Add to your recommendation service:

```python
from services.streaming.consumer_service import RecommendationEventProcessor

# Start event processor
processor = RecommendationEventProcessor()
processor.start()
```

### Model Updates

Events trigger automatic model updates:
- **User Activity** → Update user profiles
- **Recommendation Clicks** → Update click-through rates
- **Content Uploads** → Update content catalog
- **Search Events** → Update user interests

## 🔄 Model Retraining Pipeline

Events automatically trigger model retraining when thresholds are met.

### Retraining Triggers

```python
# Automatic retraining triggers:
# - Every 1000 processed events
# - Significant performance degradation
# - New content categories detected
# - User behavior pattern changes
```

### Training Data

Access training data from the event store:

```python
from services.streaming.event_store import get_event_store

event_store = get_event_store()

# Get recommendation feedback data
feedback_data = event_store.get_recommendation_feedback_for_training(days_back=30)

# Get user activity data  
activity_data = event_store.get_user_activity_for_training(days_back=30)
```

## 🚀 Quick Integration Steps

### 1. Start Streaming System
```bash
cd services/streaming
./setup.sh
```

### 2. Update Service Dependencies
Add to your service's `requirements.txt`:
```
kafka-python==2.0.2
psycopg2-binary==2.9.9
```

### 3. Configure Environment
```bash
export KAFKA_BOOTSTRAP_SERVERS=kafka:9092
export DATABASE_URL=postgresql://postgres:postgres@postgres-events:5432/events
```

### 4. Test Integration
```bash
python3 services/streaming/test_streaming.py
```

## 📈 Monitoring

Monitor your streaming system:

- **Kafka UI**: http://localhost:8090
- **Event Statistics**: Check PostgreSQL database
- **Health Checks**: Use monitoring endpoints

### Health Check Endpoints

```bash
# Overall system health
curl http://localhost:8000/health

# Kafka health
curl http://localhost:8000/health/kafka

# Database health  
curl http://localhost:8000/health/database
```

## 🔍 Troubleshooting

### Common Issues

1. **Events not appearing in Kafka**
   - Check Kafka broker is running
   - Verify topic creation
   - Check producer configuration

2. **Consumer not processing events**
   - Verify consumer group configuration
   - Check database connectivity
   - Review consumer logs

3. **Database connection issues**
   - Verify PostgreSQL is running
   - Check connection string
   - Ensure database exists

### Debug Commands

```bash
# Check Kafka topics
docker exec kafka kafka-topics --bootstrap-server localhost:9092 --list

# View topic messages
docker exec kafka kafka-console-consumer --bootstrap-server localhost:9092 --topic user_activity --from-beginning

# Check database events
psql -h localhost -p 5433 -U postgres -d events -c "SELECT COUNT(*) FROM events;"
```

## 📝 Event Schema Examples

### Publishing Events

```python
from services.streaming.kafka_producer import get_event_producer

producer = get_event_producer()

# User activity
producer.publish_user_activity(
    user_id="user_123",
    activity_type="page_view", 
    details={"page_url": "/dashboard", "duration_seconds": 45},
    session_id="session_456"
)

# Recommendation click
producer.publish_recommendation_click(
    user_id="user_123",
    recommendation_id="rec_789",
    item_id="item_456", 
    position=2,
    context={"algorithm": "collaborative_filtering"},
    session_id="session_456"
)
```

### Consuming Events

```python
from services.streaming.kafka_consumer import EventConsumer

consumer = EventConsumer(group_id="my_service")

def handle_user_activity(event):
    user_id = event.get('user_id')
    activity_type = event.get('activity_type')
    # Process the event
    print(f"User {user_id} performed {activity_type}")

consumer.register_handler('user_activity', handle_user_activity)
consumer.start_consuming(['user_activity'])
```

## 🎯 Best Practices

1. **Event Design**
   - Include sufficient context in events
   - Use consistent user/session IDs
   - Add timestamps and metadata

2. **Error Handling**
   - Implement retry logic for failed events
   - Log errors for debugging
   - Use dead letter queues for failed messages

3. **Performance**
   - Batch process events when possible
   - Use appropriate partition keys
   - Monitor consumer lag

4. **Security**
   - Validate event data
   - Use secure connections in production
   - Implement proper authentication

This integration enables real-time model updates and comprehensive event tracking across your AI platform.
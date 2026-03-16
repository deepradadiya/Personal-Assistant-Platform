# Recommendation Service API Documentation

## Overview

The Recommendation Service provides advanced AI-powered recommendations using multiple machine learning approaches including collaborative filtering, content-based filtering, deep learning models, and real-time recommendation engines.

## Base URL
```
http://localhost:8002
```

## Features

- **Traditional Models**: Collaborative filtering, content-based filtering, hybrid models
- **Deep Learning**: Neural Collaborative Filtering, DeepFM, VAE, Multi-task learning
- **Real-time Recommendations**: Session-based, trending, collaborative filtering
- **Advanced Analytics**: A/B testing, performance monitoring, explainable AI

## Endpoints

### Health Check

#### GET `/health`
Check service health status.

**Response:**
```json
{
  "status": "healthy",
  "service": "recommendation-service"
}
```

### Get Recommendations

#### POST `/recommend`
Get personalized recommendations for a user.

**Request Body:**
```json
{
  "user_id": 123,
  "content_type": "image",
  "limit": 10
}
```

**Response:**
```json
{
  "user_id": 123,
  "recommendations": [
    {
      "content_id": 456,
      "title": "Beautiful Sunset",
      "content_type": "image",
      "score": 0.95,
      "reason": "session_based",
      "model_source": "realtime_engine"
    }
  ],
  "model_version": "hybrid-realtime-v2.0",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Real-time Event Recording

#### POST `/event`
Record a real-time user interaction event.

**Request Body:**
```json
{
  "user_id": 123,
  "content_id": 456,
  "event_type": "like",
  "rating": 4.5,
  "duration": 30.5,
  "context": {
    "category": "nature",
    "device": "mobile"
  }
}
```

**Response:**
```json
{
  "status": "event_recorded",
  "timestamp": 1642248600.123
}
```

### Real-time Recommendations

#### GET `/realtime/recommendations/{user_id}`
Get real-time recommendations based on current session.

**Parameters:**
- `user_id` (path): User ID
- `limit` (query): Number of recommendations (default: 10)

**Response:**
```json
{
  "user_id": 123,
  "recommendations": [
    {
      "content_id": 789,
      "score": 0.87,
      "reason": "session_based",
      "model_source": "cooccurrence",
      "timestamp": 1642248600.123
    }
  ],
  "total_recommendations": 5
}
```

### User Session

#### GET `/session/{user_id}`
Get current user session summary.

**Response:**
```json
{
  "session_active": true,
  "session_start": 1642248000.0,
  "session_duration_minutes": 15.5,
  "total_events": 12,
  "unique_content": 8,
  "event_types": {
    "view": 8,
    "like": 3,
    "share": 1
  },
  "total_engagement_time": 450.0,
  "user_preferences": {
    "nature": 0.8,
    "technology": 0.6
  }
}
```

### Model Training

#### POST `/train`
Train recommendation models.

**Response:**
```json
{
  "status": "training_completed",
  "advanced_models": {
    "ncf": {
      "final_loss": 0.234,
      "metrics": {
        "precision_at_10": 0.25,
        "recall_at_10": 0.15,
        "ndcg_at_10": 0.28
      }
    }
  },
  "collaborative_filtering": {
    "rmse": 0.89,
    "num_users": 1000,
    "num_items": 5000
  },
  "content_based": {
    "num_contents": 5000,
    "feature_dimensions": 100
  },
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Advanced Model Predictions

#### POST `/models/advanced/predict`
Get predictions from advanced deep learning models.

**Request Body:**
```json
{
  "user_id": 123,
  "content_ids": [1, 2, 3, 4, 5],
  "model_name": "ncf"
}
```

**Response:**
```json
{
  "user_id": 123,
  "predictions": [
    {"content_id": 1, "score": 0.85},
    {"content_id": 2, "score": 0.72},
    {"content_id": 3, "score": 0.91}
  ],
  "model_used": "ncf"
}
```

### Model Information

#### GET `/models/performance`
Get performance metrics for all models.

**Response:**
```json
{
  "collaborative_filtering": {
    "rmse": 0.89,
    "precision_at_10": 0.22,
    "recall_at_10": 0.18
  },
  "content_based": {
    "precision_at_10": 0.19,
    "recall_at_10": 0.14
  },
  "hybrid": {
    "precision_at_10": 0.28,
    "recall_at_10": 0.21,
    "ndcg_at_10": 0.31
  }
}
```

#### GET `/models/advanced/info`
Get information about advanced models.

**Response:**
```json
{
  "loaded_models": ["ncf", "deepfm", "vae"],
  "ensemble_available": true,
  "model_performance": {
    "ncf": {
      "precision_at_10": 0.25,
      "recall_at_10": 0.18
    }
  },
  "data_mappings": {
    "num_users": 1000,
    "num_items": 5000
  }
}
```

### Real-time Statistics

#### GET `/stats/realtime`
Get real-time system statistics.

**Response:**
```json
{
  "active_sessions": 45,
  "total_users_tracked": 1200,
  "total_recent_events": 3400,
  "unique_items_tracked": 2800,
  "trending_items_count": 100,
  "cooccurrence_pairs": 15000,
  "system_uptime_hours": 72.5
}
```

### User Feedback

#### POST `/feedback`
Record user feedback on recommendations.

**Request Body:**
```json
{
  "user_id": 123,
  "content_id": 456,
  "rating": 4.5,
  "interaction_type": "like"
}
```

**Response:**
```json
{
  "status": "feedback_recorded"
}
```

### User Profile

#### GET `/user/{user_id}/profile`
Get comprehensive user profile and preferences.

**Response:**
```json
{
  "user_id": 123,
  "username": "john_doe",
  "email": "john@example.com",
  "interaction_stats": {
    "total_interactions": 150,
    "interaction_types": {
      "view": 100,
      "like": 30,
      "share": 20
    },
    "avg_rating": 4.2,
    "content_types": {
      "image": 80,
      "video": 40,
      "audio": 30
    }
  },
  "cf_embedding_norm": 2.34,
  "content_profile_norm": 1.87,
  "similar_users": [124, 125, 126],
  "model_weights": {
    "collaborative_filtering": 0.6,
    "content_based": 0.4
  }
}
```

## Event Types

The system supports various event types for real-time tracking:

- **view**: User viewed content
- **like**: User liked content
- **share**: User shared content
- **download**: User downloaded content
- **purchase**: User purchased content
- **comment**: User commented on content
- **bookmark**: User bookmarked content
- **follow**: User followed content creator

## Model Types

### Traditional Models

1. **Collaborative Filtering**
   - Matrix factorization with PyTorch
   - User and item embeddings
   - Handles cold start with popularity fallback

2. **Content-Based Filtering**
   - TF-IDF feature extraction
   - SVD dimensionality reduction
   - User preference profiles

3. **Hybrid Model**
   - Combines collaborative and content-based
   - Dynamic weight adjustment
   - Diversity and business rule application

### Deep Learning Models

1. **Neural Collaborative Filtering (NCF)**
   - Combines GMF and MLP
   - Non-linear user-item interactions
   - State-of-the-art performance

2. **DeepFM**
   - Factorization machines with deep learning
   - Handles both low and high-order interactions
   - Excellent for feature-rich scenarios

3. **Variational AutoEncoder (VAE)**
   - Generative model for collaborative filtering
   - Handles sparse data well
   - Provides uncertainty estimates

4. **Multi-task Learning**
   - Shared representations across tasks
   - Predicts ratings, clicks, purchases
   - Improved generalization

5. **Session-based GRU**
   - Sequential recommendation
   - Captures session dynamics
   - Real-time adaptation

6. **Attention-based Model**
   - Transformer architecture
   - Long-range dependencies
   - Interpretable attention weights

### Real-time Models

1. **Session-based Recommendations**
   - Co-occurrence matrices
   - Session timeout handling
   - Real-time updates

2. **Trending Recommendations**
   - Time-decayed popularity
   - Viral content detection
   - Freshness boost

3. **Collaborative Real-time**
   - User similarity on-the-fly
   - Jaccard similarity
   - Memory-efficient storage

## Configuration

### Model Parameters

```json
{
  "ncf": {
    "embedding_dim": 64,
    "hidden_dims": [128, 64, 32],
    "dropout": 0.2,
    "learning_rate": 0.001,
    "epochs": 50
  },
  "realtime": {
    "session_timeout_minutes": 30,
    "decay_factor": 0.95,
    "trending_window_hours": 24
  }
}
```

### Event Weights

```json
{
  "view": 1.0,
  "like": 2.0,
  "share": 3.0,
  "download": 2.5,
  "purchase": 4.0,
  "comment": 1.5
}
```

## Performance Metrics

### Accuracy Metrics
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **NDCG@K**: Normalized Discounted Cumulative Gain
- **MAP@K**: Mean Average Precision

### Business Metrics
- **Click-through Rate (CTR)**: Percentage of recommendations clicked
- **Conversion Rate**: Percentage of recommendations leading to action
- **Engagement Time**: Average time spent with recommended content
- **Coverage**: Percentage of catalog items recommended
- **Diversity**: Variety in recommendations

### System Metrics
- **Response Time**: API response latency
- **Throughput**: Requests per second
- **Memory Usage**: RAM consumption
- **Model Size**: Storage requirements

## Error Handling

### Error Response Format
```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Error Codes
- **400**: Bad Request - Invalid parameters
- **404**: Not Found - User or content not found
- **422**: Validation Error - Invalid request format
- **500**: Internal Server Error - Model or system failure

## Rate Limiting

- **Default**: 100 requests per minute per IP
- **Burst**: Up to 200 requests in 10 seconds
- **Premium**: 1000 requests per minute for authenticated users

## Caching

- **Recommendations**: 10 minutes TTL
- **User Profiles**: 1 hour TTL
- **Model Predictions**: 30 minutes TTL
- **Real-time Stats**: 5 minutes TTL

## Security

- **API Keys**: Required for production
- **Rate Limiting**: Prevents abuse
- **Input Validation**: Sanitizes all inputs
- **Privacy**: No PII in logs

## Monitoring

### Health Checks
- **Model Status**: All models loaded and functional
- **Database**: Connection and query performance
- **Redis**: Cache availability and performance
- **Memory**: Usage within limits

### Alerts
- **High Error Rate**: >5% of requests failing
- **High Latency**: >1000ms response time
- **Memory Usage**: >85% of available RAM
- **Model Performance**: Significant accuracy drop

## Development

### Local Setup
```bash
cd services/recommendation-service
pip install -r requirements.txt
uvicorn main:app --reload --port 8002
```

### Testing
```bash
python test_recommendation_service.py
```

### Docker
```bash
docker build -t recommendation-service .
docker run -p 8002:8000 recommendation-service
```

## Integration Examples

### Python Client
```python
import requests

# Get recommendations
response = requests.post('http://localhost:8002/recommend', json={
    'user_id': 123,
    'limit': 10
})
recommendations = response.json()

# Record event
requests.post('http://localhost:8002/event', json={
    'user_id': 123,
    'content_id': 456,
    'event_type': 'like',
    'rating': 4.5
})
```

### JavaScript Client
```javascript
// Get recommendations
const response = await fetch('http://localhost:8002/recommend', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
        user_id: 123,
        limit: 10
    })
});
const recommendations = await response.json();

// Record event
await fetch('http://localhost:8002/event', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
        user_id: 123,
        content_id: 456,
        event_type: 'like',
        rating: 4.5
    })
});
```

## Best Practices

### For Developers
1. **Batch Requests**: Use batch endpoints for multiple predictions
2. **Cache Results**: Cache recommendations on client side
3. **Handle Errors**: Implement proper error handling and fallbacks
4. **Monitor Performance**: Track recommendation quality metrics

### For Data Scientists
1. **Feature Engineering**: Create rich user and item features
2. **A/B Testing**: Test new models against baselines
3. **Cold Start**: Handle new users and items gracefully
4. **Bias Detection**: Monitor for algorithmic bias

### For Product Teams
1. **Business Metrics**: Focus on conversion and engagement
2. **User Experience**: Balance accuracy with diversity
3. **Explainability**: Provide reasons for recommendations
4. **Privacy**: Respect user privacy preferences
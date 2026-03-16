# 📚 API Documentation - AI Personal Assistant Platform

## 🌐 Base URL
```
Production: https://api.your-domain.com
Development: http://localhost:8000
```

## 🔐 Authentication

### JWT Token Authentication
All protected endpoints require a Bearer token in the Authorization header:
```
Authorization: Bearer <your-jwt-token>
```

### Get Authentication Token
```http
POST /auth/login
Content-Type: application/json

{
  "username": "your-username",
  "password": "your-password"
}
```

**Response:**
```json
{
  "access_token": "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9...",
  "token_type": "bearer",
  "expires_in": 86400,
  "user_id": 1,
  "username": "your-username"
}
```

## 🏠 Core Endpoints

### Health Check
```http
GET /health
```
Check the health status of all services.

**Response:**
```json
{
  "gateway_status": "healthy",
  "overall_status": "healthy",
  "services": {
    "multimodal": {"status": "healthy", "response_time": 0.05},
    "recommendation": {"status": "healthy", "response_time": 0.03},
    "search": {"status": "healthy", "response_time": 0.02},
    "llm": {"status": "healthy", "response_time": 0.08}
  },
  "timestamp": 1647422400.123
}
```

### Unified Processing
```http
POST /process
Authorization: Bearer <token>
Content-Type: application/json

{
  "query": "Find me content about machine learning",
  "user_id": 1,
  "content_type": "article",
  "include_recommendations": true,
  "include_search": true,
  "include_chat": false
}
```

**Response:**
```json
{
  "request_id": "uuid-string",
  "query": "Find me content about machine learning",
  "user_id": 1,
  "processing_time": 0.45,
  "results": {
    "search": {
      "query": "Find me content about machine learning",
      "results": [...],
      "total_results": 25,
      "search_time": 0.12
    },
    "recommendations": {
      "user_id": 1,
      "recommendations": [...],
      "model_version": "hybrid-realtime-v2.0"
    }
  }
}
```

## 💬 Chat & LLM Endpoints

### Chat Conversation
```http
POST /chat
Authorization: Bearer <token>
Content-Type: application/json

{
  "message": "What is artificial intelligence?",
  "conversation_id": "optional-conversation-id",
  "user_id": 1
}
```

**Response:**
```json
{
  "response": "Artificial intelligence (AI) is a branch of computer science...",
  "conversation_id": "conv-uuid-123",
  "model_used": "gpt-3.5-turbo",
  "processing_time": 1.23,
  "context_used": true
}
```

### Text Summarization
```http
POST /api/v1/summarize
Authorization: Bearer <token>
Content-Type: application/json

{
  "text": "Long text to summarize...",
  "max_length": 150,
  "style": "concise"
}
```

**Response:**
```json
{
  "summary": "Concise summary of the text...",
  "original_length": 1500,
  "summary_length": 120,
  "compression_ratio": 0.08,
  "model_used": "text-davinci-003"
}
```

## 🔍 Search Endpoints

### Content Search
```http
POST /api/v1/search
Authorization: Bearer <token>
Content-Type: application/json

{
  "query": "machine learning algorithms",
  "content_type": "article",
  "limit": 10
}
```

**Response:**
```json
{
  "query": "machine learning algorithms",
  "results": [
    {
      "content_id": 123,
      "title": "Introduction to Machine Learning",
      "content_type": "article",
      "score": 0.95,
      "snippet": "Machine learning is a subset of AI...",
      "created_at": "2024-01-15T10:30:00Z"
    }
  ],
  "total_results": 25,
  "search_time": 0.08
}
```

### Similar Content
```http
GET /api/v1/search/similar/{content_id}?limit=5
Authorization: Bearer <token>
```

**Response:**
```json
{
  "content_id": 123,
  "similar_content": [
    {
      "content_id": 124,
      "title": "Advanced ML Techniques",
      "similarity_score": 0.87
    }
  ],
  "total_results": 5
}
```

## 🎯 Recommendation Endpoints

### Get Recommendations
```http
POST /api/v1/recommendations
Authorization: Bearer <token>
Content-Type: application/json

{
  "user_id": 1,
  "content_type": "article",
  "limit": 10
}
```

**Response:**
```json
{
  "user_id": 1,
  "recommendations": [
    {
      "content_id": 456,
      "title": "Deep Learning Fundamentals",
      "content_type": "article",
      "score": 0.92,
      "reason": "collaborative_filtering",
      "model_source": "ncf"
    }
  ],
  "model_version": "hybrid-realtime-v2.0",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Record User Event
```http
POST /api/v1/recommendations/event
Authorization: Bearer <token>
Content-Type: application/json

{
  "user_id": 1,
  "content_id": 456,
  "event_type": "like",
  "rating": 4.5,
  "duration": 120.5,
  "context": {"category": "technology"}
}
```

**Response:**
```json
{
  "status": "event_recorded",
  "timestamp": 1647422400.123
}
```

## 📁 Multimodal Processing Endpoints

### Upload and Process Content
```http
POST /api/v1/multimodal/process
Authorization: Bearer <token>
Content-Type: multipart/form-data

file: <binary-file-data>
task: "analyze"
user_id: 1
```

**Response:**
```json
{
  "content_id": 789,
  "task": "analyze",
  "result": {
    "content_type": "image",
    "analysis": {
      "objects_detected": ["person", "car", "building"],
      "scene_description": "Urban street scene with pedestrians",
      "confidence_scores": [0.95, 0.87, 0.92]
    },
    "embeddings": [0.1, 0.2, 0.3, ...],
    "metadata": {
      "width": 1920,
      "height": 1080,
      "format": "JPEG"
    }
  },
  "processing_time": 2.34
}
```

### Process Specific Content Types

#### Image Analysis
```http
POST /api/v1/multimodal/image/analyze
Authorization: Bearer <token>
Content-Type: multipart/form-data

file: <image-file>
tasks: ["object_detection", "scene_analysis", "text_extraction"]
```

#### Audio Transcription
```http
POST /api/v1/multimodal/audio/transcribe
Authorization: Bearer <token>
Content-Type: multipart/form-data

file: <audio-file>
language: "en"
include_emotions: true
```

#### Document Processing
```http
POST /api/v1/multimodal/document/extract
Authorization: Bearer <token>
Content-Type: multipart/form-data

file: <pdf-or-docx-file>
extract_text: true
extract_images: true
```

## 📊 Analytics & Monitoring

### Service Status
```http
GET /services/status
Authorization: Bearer <token>
```

**Response:**
```json
{
  "gateway_version": "2.0.0",
  "services": {
    "multimodal": {
      "url": "http://multimodal-service:8001",
      "status": "healthy",
      "response_time_ms": 45.2,
      "models": ["clip", "whisper", "blip"]
    }
  },
  "timestamp": 1647422400.123
}
```

### User Analytics
```http
GET /analytics?user_id=1
Authorization: Bearer <token>
```

**Response:**
```json
{
  "user_id": 1,
  "total_requests": 150,
  "popular_content_types": {
    "article": 60,
    "image": 45,
    "video": 30
  },
  "recommendations_accuracy": 0.85,
  "search_effectiveness": 0.78
}
```

## 🔧 Admin Endpoints

### Rebuild Search Index
```http
POST /api/v1/search/index/rebuild
Authorization: Bearer <admin-token>
```

### Train Recommendation Models
```http
POST /api/v1/recommendations/train
Authorization: Bearer <admin-token>
```

### System Metrics
```http
GET /metrics
Authorization: Bearer <admin-token>
```

## 📝 Request/Response Formats

### Standard Error Response
```json
{
  "detail": "Error message describing what went wrong",
  "error_code": "VALIDATION_ERROR",
  "timestamp": "2024-01-15T10:30:00Z",
  "request_id": "uuid-string"
}
```

### Pagination
For endpoints that return lists, use these parameters:
- `limit`: Number of items to return (default: 10, max: 100)
- `offset`: Number of items to skip (default: 0)

### Filtering
Many endpoints support filtering:
- `content_type`: Filter by content type
- `created_after`: ISO 8601 timestamp
- `created_before`: ISO 8601 timestamp
- `user_id`: Filter by user

## 🚀 Rate Limits

- **Default**: 100 requests per minute per IP
- **Authenticated**: 1000 requests per minute per user
- **Upload endpoints**: 10 requests per minute per user
- **Admin endpoints**: 50 requests per minute per admin

Rate limit headers are included in responses:
```
X-RateLimit-Limit: 100
X-RateLimit-Remaining: 95
X-RateLimit-Reset: 1647422460
```

## 🔍 Status Codes

- `200`: Success
- `201`: Created
- `400`: Bad Request
- `401`: Unauthorized
- `403`: Forbidden
- `404`: Not Found
- `422`: Validation Error
- `429`: Rate Limit Exceeded
- `500`: Internal Server Error
- `503`: Service Unavailable

## 📚 SDKs and Examples

### Python SDK Example
```python
import requests

# Authentication
response = requests.post('http://localhost:8000/auth/login', json={
    'username': 'demo',
    'password': 'password'
})
token = response.json()['access_token']

# Make authenticated request
headers = {'Authorization': f'Bearer {token}'}
response = requests.post('http://localhost:8000/search', 
    headers=headers,
    json={'query': 'machine learning', 'limit': 5}
)
results = response.json()
```

### JavaScript/Node.js Example
```javascript
// Authentication
const authResponse = await fetch('http://localhost:8000/auth/login', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({username: 'demo', password: 'password'})
});
const {access_token} = await authResponse.json();

// Make authenticated request
const response = await fetch('http://localhost:8000/chat', {
  method: 'POST',
  headers: {
    'Authorization': `Bearer ${access_token}`,
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    message: 'What is AI?',
    user_id: 1
  })
});
const result = await response.json();
```

### cURL Examples
```bash
# Get token
TOKEN=$(curl -s -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","password":"password"}' | jq -r .access_token)

# Upload file
curl -X POST http://localhost:8000/api/v1/multimodal/process \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@image.jpg" \
  -F "task=analyze"

# Search content
curl -X POST http://localhost:8000/api/v1/search \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"AI research","limit":5}'
```

---

**API Version**: 2.0.0  
**Last Updated**: March 16, 2026  
**Interactive Docs**: http://localhost:8000/docs
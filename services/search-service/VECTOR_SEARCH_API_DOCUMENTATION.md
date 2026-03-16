# Vector Search Service API Documentation

## Overview

The Enhanced Vector Search Service provides comprehensive FAISS-based vector search capabilities with multimodal embedding support. It integrates with the Multimodal AI Service to generate embeddings and offers advanced similarity search functionality.

## Base URL
```
http://localhost:8002
```

## Authentication
Currently, the service operates without authentication. In production, implement proper authentication middleware.

## API Endpoints

### Health Check

#### GET /health
Check service health and get system status.

**Response:**
```json
{
  "status": "healthy",
  "service": "enhanced-vector-search-service",
  "version": "2.0.0",
  "multimodal_service": {
    "status": "healthy",
    "multimodal_service": {...},
    "embedding_manager_stats": {...}
  },
  "vector_engine": {
    "index_type": "hnsw",
    "embedding_dimension": 384,
    "total_vectors": 1000,
    "content_mappings": 1000,
    "metadata_entries": 1000,
    "use_gpu": false,
    "gpu_available": false,
    "stats": {...}
  }
}
```

---

## Embedding Management

### Add Single Embedding

#### POST /embeddings/add
Add a single embedding to the vector index.

**Request Body:**
```json
{
  "content_id": 123,
  "embedding": [0.1, 0.2, 0.3, ...],  // 384-dimensional vector
  "metadata": {
    "content_type": "text",
    "title": "Document Title",
    "user_id": 1,
    "created_at": "2024-01-01T00:00:00Z"
  }
}
```

**Response:**
```json
{
  "status": "success",
  "content_id": 123,
  "message": "Embedding added successfully"
}
```

### Add Batch Embeddings

#### POST /embeddings/batch
Add multiple embeddings in batch for efficiency.

**Request Body:**
```json
{
  "embeddings": [
    {
      "content_id": 123,
      "embedding": [0.1, 0.2, 0.3, ...],
      "metadata": {...}
    },
    {
      "content_id": 124,
      "embedding": [0.4, 0.5, 0.6, ...],
      "metadata": {...}
    }
  ]
}
```

**Response:**
```json
{
  "status": "completed",
  "result": {
    "successful": 2,
    "failed": 0,
    "total_vectors": 1002
  }
}
```

### Generate Embedding for Content

#### POST /embeddings/generate/{content_id}
Generate embedding for a specific content item using the multimodal service.

**Path Parameters:**
- `content_id` (integer): ID of the content item

**Response:**
```json
{
  "status": "success",
  "content_id": 123,
  "embedding_dimension": 384,
  "text_processed": "Document title and description..."
}
```

### Generate Batch Embeddings

#### POST /embeddings/generate/batch
Generate embeddings for multiple content items (background task).

**Request Body:**
```json
[123, 124, 125, 126]  // Array of content IDs
```

**Response:**
```json
{
  "status": "started",
  "message": "Batch processing started for 4 content items",
  "content_ids": [123, 124, 125, 126]
}
```

### Remove Embedding

#### DELETE /embeddings/{content_id}
Remove an embedding from the index.

**Path Parameters:**
- `content_id` (integer): ID of the content to remove

**Response:**
```json
{
  "status": "success",
  "content_id": 123,
  "message": "Embedding removed successfully"
}
```

---

## Search Operations

### Similarity Search

#### POST /search/similarity
Search for similar content using embedding similarity.

**Request Body:**
```json
{
  "query_embedding": [0.1, 0.2, 0.3, ...],  // 384-dimensional vector
  "k": 10,
  "content_type_filter": "text",  // Optional
  "metadata_filters": {           // Optional
    "user_id": 1,
    "category": "documents"
  }
}
```

**Response:**
```json
{
  "query_type": "similarity",
  "results": [
    {
      "content_id": 456,
      "similarity_score": 0.95,
      "distance": 0.05,
      "metadata": {
        "content_type": "text",
        "title": "Similar Document",
        "user_id": 1
      }
    }
  ],
  "total_results": 10
}
```

### Text Search

#### POST /search/text
Search using text query (generates embedding automatically).

**Request Body:**
```json
{
  "query": "machine learning algorithms",
  "k": 10,
  "content_type_filter": "text",  // Optional
  "metadata_filters": {           // Optional
    "user_id": 1
  }
}
```

**Response:**
```json
{
  "query": "machine learning algorithms",
  "query_type": "text",
  "results": [
    {
      "content_id": 789,
      "similarity_score": 0.92,
      "distance": 0.08,
      "metadata": {
        "content_type": "text",
        "title": "ML Algorithms Guide"
      }
    }
  ],
  "total_results": 8
}
```

### Find Similar Content

#### POST /search/similar
Find content similar to a given content item.

**Request Body:**
```json
{
  "content_id": 123,
  "k": 5,
  "content_type_filter": "text"  // Optional
}
```

**Response:**
```json
{
  "content_id": 123,
  "similar_content": [
    {
      "content_id": 456,
      "similarity_score": 0.88,
      "distance": 0.12,
      "metadata": {...}
    }
  ],
  "total_results": 5
}
```

---

## Index Management

### Rebuild Index

#### POST /index/rebuild
Rebuild the entire vector index from database content (background task).

**Response:**
```json
{
  "status": "started",
  "message": "Index rebuild started for 1000 content items"
}
```

### Optimize Index

#### POST /index/optimize
Optimize the vector index for better performance.

**Response:**
```json
{
  "status": "optimized",
  "index_trained": true
}
```

### Get Index Statistics

#### GET /index/stats
Get comprehensive index statistics.

**Response:**
```json
{
  "vector_engine": {
    "index_type": "hnsw",
    "embedding_dimension": 384,
    "total_vectors": 1000,
    "content_mappings": 1000,
    "metadata_entries": 1000,
    "use_gpu": false,
    "gpu_available": false,
    "stats": {
      "total_vectors": 1000,
      "last_updated": "2024-01-01T12:00:00Z",
      "index_builds": 1,
      "searches_performed": 150
    },
    "index_parameters": {
      "nlist": 100,
      "nprobe": 10
    }
  },
  "embedding_manager": {
    "multimodal_service_url": "http://localhost:8001",
    "batch_size": 32,
    "timeout": 300,
    "stats": {
      "embeddings_generated": 500,
      "api_calls_made": 125,
      "errors_encountered": 2,
      "last_generation": "2024-01-01T11:30:00Z"
    }
  }
}
```

---

## Multimodal Content Processing

### Process Multimodal Content

#### POST /multimodal/process
Process uploaded multimodal content and generate embeddings.

**Request:**
- Form data with file upload
- Optional: `content_id` parameter

**Response:**
```json
{
  "status": "success",
  "content_id": 123,
  "content_type": "image",
  "embedding_dimension": 384,
  "metadata": {
    "content_type": "image",
    "title": "uploaded_image.jpg",
    "ai_analysis": {...},
    "summary": "Image shows a landscape with mountains..."
  }
}
```

---

## Error Responses

### Standard Error Format
```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common HTTP Status Codes
- `200`: Success
- `400`: Bad Request (invalid parameters)
- `404`: Not Found (content not found)
- `500`: Internal Server Error

---

## Data Models

### Embedding Request
```json
{
  "content_id": "integer",
  "embedding": "array of floats (384 dimensions)",
  "metadata": "object (optional)"
}
```

### Search Result
```json
{
  "content_id": "integer",
  "similarity_score": "float (0-1)",
  "distance": "float",
  "metadata": "object"
}
```

### Index Statistics
```json
{
  "total_vectors": "integer",
  "embedding_dimension": "integer",
  "index_type": "string",
  "searches_performed": "integer",
  "last_updated": "ISO datetime string"
}
```

---

## Usage Examples

### Python Client Example
```python
import requests
import numpy as np

# Add embedding
embedding_data = {
    "content_id": 123,
    "embedding": np.random.rand(384).tolist(),
    "metadata": {"content_type": "text", "title": "Test Document"}
}

response = requests.post(
    "http://localhost:8002/embeddings/add",
    json=embedding_data
)
print(response.json())

# Search with text
search_data = {
    "query": "machine learning",
    "k": 5,
    "content_type_filter": "text"
}

response = requests.post(
    "http://localhost:8002/search/text",
    json=search_data
)
results = response.json()
print(f"Found {results['total_results']} similar items")
```

### JavaScript Client Example
```javascript
// Add embedding
const embeddingData = {
  content_id: 123,
  embedding: Array.from({length: 384}, () => Math.random()),
  metadata: {content_type: "text", title: "Test Document"}
};

fetch('http://localhost:8002/embeddings/add', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify(embeddingData)
})
.then(response => response.json())
.then(data => console.log(data));

// Search with text
const searchData = {
  query: "machine learning",
  k: 5,
  content_type_filter: "text"
};

fetch('http://localhost:8002/search/text', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify(searchData)
})
.then(response => response.json())
.then(results => console.log(`Found ${results.total_results} items`));
```

---

## Performance Considerations

### Index Types
- **Flat**: Exact search, best for small datasets (<10K vectors)
- **IVF**: Approximate search, good for medium datasets (10K-1M vectors)
- **HNSW**: Fast approximate search, best for large datasets (>100K vectors)
- **PQ**: Memory-efficient, good for very large datasets with memory constraints

### Optimization Tips
1. Use batch operations for adding multiple embeddings
2. Choose appropriate index type based on dataset size
3. Use content type and metadata filters to reduce search space
4. Regularly optimize the index for better performance
5. Monitor index statistics to understand usage patterns

### Scaling Recommendations
- For datasets >1M vectors, consider using GPU acceleration
- Implement index sharding for very large datasets
- Use background tasks for expensive operations
- Cache frequently accessed embeddings
- Monitor memory usage and optimize accordingly
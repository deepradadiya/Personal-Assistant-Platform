# Multimodal Service API Documentation

## Overview

The Multimodal Service provides comprehensive AI-powered processing for various content types including images, audio, video, text, and documents. It offers both basic and advanced processing capabilities with state-of-the-art machine learning models.

## Base URL
```
http://localhost:8001
```

## Authentication
Currently, no authentication is required. In production, implement proper API key or OAuth authentication.

## Content Types Supported

- **Images**: JPG, JPEG, PNG, GIF, BMP, WebP
- **Audio**: MP3, WAV, FLAC, M4A, OGG
- **Video**: MP4, AVI, MOV, MKV, WebM
- **Documents**: PDF, DOCX, DOC, XLSX, CSV
- **Text**: TXT, MD

## Endpoints

### Health Check

#### GET `/health`
Check service health status.

**Response:**
```json
{
  "status": "healthy",
  "service": "multimodal-service"
}
```

### Process Content

#### POST `/process`
Process content with specified task.

**Request Body:**
```json
{
  "content_id": 123,
  "file_path": "/path/to/file.jpg",
  "content_type": "image",
  "task": "comprehensive_analysis"
}
```

**Response:**
```json
{
  "content_id": 123,
  "task": "comprehensive_analysis",
  "result": {
    "image_properties": {...},
    "caption": {...},
    "objects": {...}
  },
  "embeddings": [0.1, 0.2, ...],
  "processing_time": 2.34
}
```

### Upload and Process

#### POST `/upload-and-process`
Upload a file and process it immediately.

**Request:**
- `file`: Multipart file upload
- `task`: Processing task (form field)
- `user_id`: Optional user ID (form field)

**Response:**
```json
{
  "content_id": null,
  "task": "analyze",
  "result": {...},
  "embeddings": [...],
  "processing_time": 1.23
}
```

### Batch Processing

#### POST `/batch_process`
Process multiple content items in batch.

**Request Body:**
```json
[
  {
    "content_id": 1,
    "file_path": "/path/to/file1.jpg",
    "content_type": "image",
    "task": "analyze"
  },
  {
    "content_id": 2,
    "file_path": "/path/to/file2.mp3",
    "content_type": "audio",
    "task": "transcribe"
  }
]
```

**Response:**
```json
{
  "batch_results": [
    {
      "content_id": 1,
      "status": "success",
      "result": {...}
    },
    {
      "content_id": 2,
      "status": "success",
      "result": {...}
    }
  ],
  "total_processed": 2,
  "successful": 2,
  "failed": 0
}
```

### Get Available Models

#### GET `/models`
Get list of available models for each content type.

**Response:**
```json
{
  "image_models": {
    "basic": ["clip", "resnet", "blip"],
    "advanced": ["clip", "blip", "detr", "vit", "resnet50"]
  },
  "audio_models": {
    "basic": ["whisper", "wav2vec"],
    "advanced": ["whisper", "wav2vec2", "ast", "emotion_recognition"]
  },
  "video_models": ["videomae", "clip", "frame_analysis"],
  "text_models": ["bert", "roberta", "sentence-transformers"],
  "document_models": ["pymupdf", "python-docx", "pandas", "tesseract"]
}
```

### Get Available Tasks

#### GET `/tasks`
Get list of available tasks for each content type.

**Response:**
```json
{
  "image_tasks": {
    "basic": ["extract_features", "caption", "object_detection", "analyze"],
    "advanced": ["comprehensive_analysis", "scene_understanding", "style_analysis", "color_analysis", "composition_analysis", "similarity_search"]
  },
  "audio_tasks": {
    "basic": ["transcribe", "extract_features", "analyze"],
    "advanced": ["comprehensive_analysis", "transcribe_detailed", "audio_classification", "emotion_recognition", "music_analysis", "speech_analysis", "audio_fingerprint"]
  },
  "video_tasks": ["extract_features", "summarize", "analyze", "extract_frames"],
  "text_tasks": ["extract_features", "summarize", "sentiment", "analyze"],
  "document_tasks": ["extract_text", "analyze", "extract_metadata", "extract_tables"]
}
```

## Task Descriptions

### Image Tasks

#### Basic Tasks
- **extract_features**: Extract CLIP embeddings for similarity search
- **caption**: Generate image captions using BLIP
- **object_detection**: Detect objects using basic CV methods
- **analyze**: Comprehensive basic analysis

#### Advanced Tasks
- **comprehensive_analysis**: Full analysis with multiple models
- **scene_understanding**: Classify scenes and contexts
- **style_analysis**: Analyze artistic style and aesthetics
- **color_analysis**: Analyze color composition and harmony
- **composition_analysis**: Analyze visual composition
- **similarity_search**: Extract optimized features for similarity

### Audio Tasks

#### Basic Tasks
- **transcribe**: Basic speech-to-text using Whisper
- **extract_features**: Extract Wav2Vec2 embeddings
- **analyze**: Basic audio analysis

#### Advanced Tasks
- **comprehensive_analysis**: Full audio analysis suite
- **transcribe_detailed**: Detailed transcription with timestamps
- **audio_classification**: Classify audio content type
- **emotion_recognition**: Recognize emotions in speech
- **music_analysis**: Analyze musical content
- **speech_analysis**: Analyze speech characteristics
- **audio_fingerprint**: Generate audio fingerprint

### Video Tasks
- **extract_features**: Extract frame-based features
- **summarize**: Generate video summary
- **analyze**: Comprehensive video analysis
- **extract_frames**: Extract key frames

### Text Tasks
- **extract_features**: Extract sentence embeddings
- **summarize**: Generate text summary
- **sentiment**: Analyze sentiment
- **analyze**: Comprehensive text analysis

### Document Tasks
- **extract_text**: Extract text from documents
- **analyze**: Analyze document structure and content
- **extract_metadata**: Extract document metadata
- **extract_tables**: Extract tables from documents

## Response Formats

### Image Analysis Response
```json
{
  "image_properties": {
    "width": 1920,
    "height": 1080,
    "aspect_ratio": 1.78,
    "total_pixels": 2073600
  },
  "caption": {
    "primary_caption": "A beautiful sunset over mountains",
    "detailed_descriptions": [...]
  },
  "objects": {
    "objects_detected": 3,
    "objects": [
      {
        "label": "mountain",
        "confidence": 0.95,
        "bbox": [100, 200, 300, 400]
      }
    ]
  },
  "colors": {
    "dominant_colors": [...],
    "color_harmony": {...}
  }
}
```

### Audio Analysis Response
```json
{
  "audio_properties": {
    "duration_seconds": 30.5,
    "sample_rate": 16000,
    "rms_energy": {...}
  },
  "transcription": {
    "full_transcription": "Hello, this is a test recording",
    "language": "en",
    "segments": [...]
  },
  "classification": {
    "primary_classification": "speech",
    "categories": {...}
  }
}
```

### Document Analysis Response
```json
{
  "text_stats": {
    "character_count": 1500,
    "word_count": 250,
    "sentence_count": 15
  },
  "document_info": {
    "file_type": "pdf",
    "page_count": 3
  },
  "extracted_entities": {
    "emails": ["test@example.com"],
    "urls": ["https://example.com"]
  }
}
```

## Error Handling

### Error Response Format
```json
{
  "detail": "Error message describing what went wrong"
}
```

### Common Error Codes
- **400**: Bad Request - Invalid parameters or unsupported content type
- **404**: Not Found - File not found
- **422**: Validation Error - Invalid request format
- **500**: Internal Server Error - Processing failed

## Rate Limiting

Currently no rate limiting is implemented. In production, implement appropriate rate limiting based on:
- Requests per minute per IP
- Processing time limits
- File size limits

## File Size Limits

- **Images**: 50MB max
- **Audio**: 100MB max
- **Video**: 500MB max
- **Documents**: 100MB max

## Performance Considerations

- **GPU Acceleration**: Automatically uses GPU if available
- **Batch Processing**: Use batch endpoints for multiple files
- **Caching**: Results are not cached by default
- **Async Processing**: All processing is asynchronous

## Examples

### Process an Image
```bash
curl -X POST "http://localhost:8001/upload-and-process" \
  -F "file=@image.jpg" \
  -F "task=comprehensive_analysis"
```

### Transcribe Audio
```bash
curl -X POST "http://localhost:8001/upload-and-process" \
  -F "file=@audio.wav" \
  -F "task=transcribe_detailed"
```

### Analyze Document
```bash
curl -X POST "http://localhost:8001/upload-and-process" \
  -F "file=@document.pdf" \
  -F "task=analyze"
```

## Integration with Other Services

The Multimodal Service integrates with:
- **Search Service**: Provides embeddings for vector search
- **Recommendation Service**: Provides content features
- **LLM Service**: Provides processed content for Q&A
- **API Gateway**: Unified access point

## Development and Testing

### Running Tests
```bash
cd services/multimodal-service
python test_multimodal.py
```

### Local Development
```bash
cd services/multimodal-service
pip install -r requirements.txt
uvicorn main:app --reload --port 8001
```

### Docker Development
```bash
docker build -t multimodal-service .
docker run -p 8001:8000 multimodal-service
```
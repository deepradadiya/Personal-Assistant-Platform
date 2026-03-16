from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.schemas import MultimodalRequest, MultimodalResponse
from processors.image_processor import ImageProcessor
from processors.advanced_image_processor import AdvancedImageProcessor
from processors.audio_processor import AudioProcessor
from processors.advanced_audio_processor import AdvancedAudioProcessor
from processors.video_processor import VideoProcessor
from processors.text_processor import TextProcessor
from processors.document_processor import DocumentProcessor
from engines.multimodal_engine import MultimodalAIEngine
import time
import uuid
from typing import List

app = FastAPI(title="Multimodal AI Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize processors
image_processor = ImageProcessor()
advanced_image_processor = AdvancedImageProcessor()
audio_processor = AudioProcessor()
advanced_audio_processor = AdvancedAudioProcessor()
video_processor = VideoProcessor()
text_processor = TextProcessor()
document_processor = DocumentProcessor()

# Initialize the comprehensive multimodal AI engine
multimodal_engine = MultimodalAIEngine(device="auto")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "multimodal-service"}

@app.post("/process", response_model=MultimodalResponse)
async def process_content(request: MultimodalRequest):
    start_time = time.time()
    
    try:
        # Determine processor based on content type and task
        if request.content_type == "image":
            if request.task in ["comprehensive_analysis", "object_detection", "scene_understanding", 
                               "style_analysis", "color_analysis", "composition_analysis"]:
                result = await advanced_image_processor.process(request.file_path, request.task)
            else:
                result = await image_processor.process(request.file_path, request.task)
                
        elif request.content_type == "audio":
            if request.task in ["comprehensive_analysis", "transcribe_detailed", "audio_classification",
                               "emotion_recognition", "music_analysis", "speech_analysis"]:
                result = await advanced_audio_processor.process(request.file_path, request.task)
            else:
                result = await audio_processor.process(request.file_path, request.task)
                
        elif request.content_type == "video":
            result = await video_processor.process(request.file_path, request.task)
            
        elif request.content_type == "text":
            result = await text_processor.process(request.file_path, request.task)
            
        elif request.content_type == "document":
            result = await document_processor.process(request.file_path, request.task)
            
        else:
            raise HTTPException(status_code=400, detail="Unsupported content type")
        
        processing_time = time.time() - start_time
        
        return MultimodalResponse(
            content_id=request.content_id,
            task=request.task,
            result=result["output"],
            embeddings=result.get("embeddings"),
            processing_time=processing_time
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-and-process")
async def upload_and_process(
    file: UploadFile = File(...),
    task: str = "extract_features"
):
    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_extension = file.filename.split('.')[-1] if '.' in file.filename else ''
    file_path = f"/tmp/{file_id}.{file_extension}"
    
    with open(file_path, "wb") as buffer:
        content = await file.read()
        buffer.write(content)
    
    # Determine content type from file extension
    content_type = "text"
    if file_extension.lower() in ['jpg', 'jpeg', 'png', 'gif', 'bmp', 'webp']:
        content_type = "image"
    elif file_extension.lower() in ['mp3', 'wav', 'flac', 'm4a', 'ogg']:
        content_type = "audio"
    elif file_extension.lower() in ['mp4', 'avi', 'mov', 'mkv', 'webm']:
        content_type = "video"
    elif file_extension.lower() in ['pdf', 'docx', 'doc', 'xlsx', 'csv']:
        content_type = "document"
    
    # Process the file
    request = MultimodalRequest(
        file_path=file_path,
        content_type=content_type,
        task=task
    )
    
    return await process_content(request)

@app.get("/models")
async def get_available_models():
    return {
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

@app.get("/tasks")
async def get_available_tasks():
    return {
        "image_tasks": {
            "basic": ["extract_features", "caption", "object_detection", "analyze"],
            "advanced": ["comprehensive_analysis", "scene_understanding", "style_analysis", 
                        "color_analysis", "composition_analysis", "similarity_search"]
        },
        "audio_tasks": {
            "basic": ["transcribe", "extract_features", "analyze"],
            "advanced": ["comprehensive_analysis", "transcribe_detailed", "audio_classification",
                        "emotion_recognition", "music_analysis", "speech_analysis", "audio_fingerprint"]
        },
        "video_tasks": ["extract_features", "summarize", "analyze", "extract_frames"],
        "text_tasks": ["extract_features", "summarize", "sentiment", "analyze"],
        "document_tasks": ["extract_text", "analyze", "extract_metadata", "extract_tables"]
    }

@app.post("/batch_process")
async def batch_process_content(
    content_requests: List[MultimodalRequest]
):
    """Process multiple content items in batch"""
    
    results = []
    
    for request in content_requests:
        try:
            result = await process_content(request)
            results.append({
                "content_id": request.content_id,
                "status": "success",
                "result": result
            })
        except Exception as e:
            results.append({
                "content_id": request.content_id,
                "status": "error",
                "error": str(e)
            })
    
    return {
        "batch_results": results,
        "total_processed": len(results),
        "successful": len([r for r in results if r["status"] == "success"]),
        "failed": len([r for r in results if r["status"] == "error"])
    }

# New Multimodal AI Engine Endpoints

@app.post("/ai-engine/process-image")
async def ai_engine_process_image(
    file: UploadFile = File(...),
    task: str = "comprehensive"
):
    """Process image using the comprehensive AI engine"""
    
    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_extension = file.filename.split('.')[-1] if '.' in file.filename else 'jpg'
    file_path = f"/tmp/{file_id}.{file_extension}"
    
    with open(file_path, "wb") as buffer:
        content = await file.read()
        buffer.write(content)
    
    try:
        result = await multimodal_engine.process_image(file_path, task)
        
        # Clean up temporary file
        os.remove(file_path)
        
        return {
            "status": "success",
            "content_type": "image",
            "task": task,
            "result": result
        }
    except Exception as e:
        # Clean up temporary file
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai-engine/process-video")
async def ai_engine_process_video(
    file: UploadFile = File(...),
    task: str = "comprehensive"
):
    """Process video using the comprehensive AI engine"""
    
    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_extension = file.filename.split('.')[-1] if '.' in file.filename else 'mp4'
    file_path = f"/tmp/{file_id}.{file_extension}"
    
    with open(file_path, "wb") as buffer:
        content = await file.read()
        buffer.write(content)
    
    try:
        result = await multimodal_engine.process_video(file_path, task)
        
        # Clean up temporary file
        os.remove(file_path)
        
        return {
            "status": "success",
            "content_type": "video",
            "task": task,
            "result": result
        }
    except Exception as e:
        # Clean up temporary file
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai-engine/process-audio")
async def ai_engine_process_audio(
    file: UploadFile = File(...),
    task: str = "comprehensive"
):
    """Process audio using the comprehensive AI engine"""
    
    # Save uploaded file
    file_id = str(uuid.uuid4())
    file_extension = file.filename.split('.')[-1] if '.' in file.filename else 'wav'
    file_path = f"/tmp/{file_id}.{file_extension}"
    
    with open(file_path, "wb") as buffer:
        content = await file.read()
        buffer.write(content)
    
    try:
        result = await multimodal_engine.process_audio(file_path, task)
        
        # Clean up temporary file
        os.remove(file_path)
        
        return {
            "status": "success",
            "content_type": "audio",
            "task": task,
            "result": result
        }
    except Exception as e:
        # Clean up temporary file
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ai-engine/process-text")
async def ai_engine_process_text(
    text: str,
    task: str = "comprehensive"
):
    """Process text using the comprehensive AI engine"""
    
    try:
        result = await multimodal_engine.process_text(text, task)
        
        return {
            "status": "success",
            "content_type": "text",
            "task": task,
            "result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ai-engine/info")
async def get_ai_engine_info():
    """Get information about the AI engine capabilities"""
    
    try:
        model_info = multimodal_engine.get_model_info()
        supported_formats = multimodal_engine.get_supported_formats()
        
        return {
            "engine_info": model_info,
            "supported_formats": supported_formats,
            "available_tasks": {
                "image": ["comprehensive", "embeddings", "clip", "features", "vit", "caption", "description", "objects", "detection", "scene", "understanding"],
                "video": ["comprehensive", "frames", "analysis"],
                "audio": ["comprehensive", "transcribe", "speech", "features", "embeddings", "classification"],
                "text": ["comprehensive", "embeddings", "features", "analysis", "summarize"]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
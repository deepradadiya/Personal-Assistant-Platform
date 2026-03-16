from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from llm_engine.chat_engine import ChatEngine
from llm_engine.summarization_engine import SummarizationEngine
from llm_engine.qa_engine import QAEngine
import time

app = FastAPI(title="LLM Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    user_id: Optional[int] = None
    context: Optional[Dict[str, Any]] = None

class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    model_used: str
    processing_time: float
    context_used: bool

class SummarizationRequest(BaseModel):
    text: str
    max_length: Optional[int] = 150
    min_length: Optional[int] = 30
    style: Optional[str] = "concise"  # concise, detailed, bullet_points

class SummarizationResponse(BaseModel):
    summary: str
    original_length: int
    summary_length: int
    compression_ratio: float
    model_used: str

class QARequest(BaseModel):
    question: str
    context: Optional[str] = None
    content_ids: Optional[List[int]] = None
    user_id: Optional[int] = None

class QAResponse(BaseModel):
    answer: str
    confidence: float
    sources: List[Dict[str, Any]]
    model_used: str

# Initialize engines
chat_engine = ChatEngine()
summarization_engine = SummarizationEngine()
qa_engine = QAEngine()

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "llm-service"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    start_time = time.time()
    
    try:
        response = await chat_engine.generate_response(
            message=request.message,
            conversation_id=request.conversation_id,
            user_id=request.user_id,
            context=request.context
        )
        
        processing_time = time.time() - start_time
        
        return ChatResponse(
            response=response["response"],
            conversation_id=response["conversation_id"],
            model_used=response["model_used"],
            processing_time=processing_time,
            context_used=response.get("context_used", False)
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/summarize", response_model=SummarizationResponse)
async def summarize_text(request: SummarizationRequest):
    try:
        result = await summarization_engine.summarize(
            text=request.text,
            max_length=request.max_length,
            min_length=request.min_length,
            style=request.style
        )
        
        return SummarizationResponse(
            summary=result["summary"],
            original_length=len(request.text),
            summary_length=len(result["summary"]),
            compression_ratio=len(result["summary"]) / len(request.text),
            model_used=result["model_used"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/qa", response_model=QAResponse)
async def question_answering(request: QARequest):
    try:
        result = await qa_engine.answer_question(
            question=request.question,
            context=request.context,
            content_ids=request.content_ids,
            user_id=request.user_id
        )
        
        return QAResponse(
            answer=result["answer"],
            confidence=result["confidence"],
            sources=result["sources"],
            model_used=result["model_used"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def get_available_models():
    return {
        "chat_models": await chat_engine.get_available_models(),
        "summarization_models": await summarization_engine.get_available_models(),
        "qa_models": await qa_engine.get_available_models()
    }

@app.get("/conversation/{conversation_id}")
async def get_conversation_history(conversation_id: str):
    try:
        history = await chat_engine.get_conversation_history(conversation_id)
        return {"conversation_id": conversation_id, "history": history}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/conversation/{conversation_id}")
async def clear_conversation(conversation_id: str):
    try:
        await chat_engine.clear_conversation(conversation_id)
        return {"status": "conversation_cleared", "conversation_id": conversation_id}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/batch/summarize")
async def batch_summarize(content_ids: List[int]):
    try:
        results = await summarization_engine.batch_summarize(content_ids)
        return {"results": results, "total_processed": len(results)}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
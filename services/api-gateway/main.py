from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import httpx
import os
from typing import Optional, Dict, Any
import time
import uuid
import logging
from pydantic import BaseModel

# Import local modules
from .config import config
from .middleware import (
    RequestLoggingMiddleware, 
    RateLimitMiddleware, 
    ErrorHandlingMiddleware,
    RecommendationClickMiddleware,
    ContentUploadMiddleware,
    auth
)
from .routes import auth as auth_routes, proxy as proxy_routes

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="AI Assistant Platform API Gateway",
    version=config.SERVICE_VERSION,
    description="Unified API Gateway for AI Personal Assistant Platform",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(ErrorHandlingMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RecommendationClickMiddleware)
app.add_middleware(ContentUploadMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_minute=config.RATE_LIMIT_REQUESTS)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth_routes.router)
app.include_router(proxy_routes.router)

# Security
security = HTTPBearer(auto_error=False)

# Request Models
class UnifiedRequest(BaseModel):
    query: str
    user_id: Optional[int] = None
    content_type: Optional[str] = None
    task: Optional[str] = "analyze"
    include_recommendations: bool = True
    include_search: bool = True
    include_chat: bool = False

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    user_id: Optional[int] = None

@app.get("/")
async def root():
    return {
        "service": "AI Assistant Platform API Gateway",
        "version": config.SERVICE_VERSION,
        "status": "healthy",
        "available_endpoints": [
            "/health",
            "/process",
            "/chat",
            "/search",
            "/recommend",
            "/upload",
            "/services/status",
            "/auth/login",
            "/auth/register",
            "/api/v1/*"
        ]
    }

@app.get("/health")
async def health_check():
    """Health check for the API Gateway and all services"""
    services_status = {}
    
    services = {
        "multimodal": config.MULTIMODAL_SERVICE_URL,
        "recommendation": config.RECOMMENDATION_SERVICE_URL,
        "search": config.SEARCH_SERVICE_URL,
        "llm": config.LLM_SERVICE_URL
    }
    
    async with httpx.AsyncClient(timeout=5.0) as client:
        for service_name, service_url in services.items():
            try:
                response = await client.get(f"{service_url}/health")
                services_status[service_name] = {
                    "status": "healthy" if response.status_code == 200 else "unhealthy",
                    "response_time": response.elapsed.total_seconds()
                }
            except Exception as e:
                services_status[service_name] = {
                    "status": "unhealthy",
                    "error": str(e)
                }
    
    overall_status = "healthy" if all(
        s["status"] == "healthy" for s in services_status.values()
    ) else "degraded"
    
    return {
        "gateway_status": "healthy",
        "overall_status": overall_status,
        "services": services_status,
        "timestamp": time.time()
    }

@app.post("/process")
async def unified_processing(
    request: UnifiedRequest,
    token_data: dict = Depends(auth.verify_token)
):
    """Unified endpoint that processes requests across multiple services"""
    
    start_time = time.time()
    results = {
        "request_id": str(uuid.uuid4()),
        "query": request.query,
        "user_id": request.user_id or token_data.get("user_id"),
        "processing_time": 0,
        "results": {}
    }
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        
        # Search for relevant content
        if request.include_search:
            try:
                search_response = await client.post(
                    f"{config.SEARCH_SERVICE_URL}/search",
                    json={
                        "query": request.query,
                        "content_type": request.content_type,
                        "user_id": results["user_id"],
                        "limit": 10
                    }
                )
                
                if search_response.status_code == 200:
                    results["results"]["search"] = search_response.json()
                else:
                    results["results"]["search"] = {"error": "Search service unavailable"}
                    
            except Exception as e:
                results["results"]["search"] = {"error": str(e)}
        
        # Get recommendations
        if request.include_recommendations and results["user_id"]:
            try:
                rec_response = await client.post(
                    f"{config.RECOMMENDATION_SERVICE_URL}/recommend",
                    json={
                        "user_id": results["user_id"],
                        "content_type": request.content_type,
                        "limit": 5
                    }
                )
                
                if rec_response.status_code == 200:
                    results["results"]["recommendations"] = rec_response.json()
                else:
                    results["results"]["recommendations"] = {"error": "Recommendation service unavailable"}
                    
            except Exception as e:
                results["results"]["recommendations"] = {"error": str(e)}
        
        # Chat/QA processing
        if request.include_chat:
            try:
                # Prepare context from search results
                context = {}
                if "search" in results["results"] and "results" in results["results"]["search"]:
                    context["search_results"] = results["results"]["search"]["results"][:3]
                
                chat_response = await client.post(
                    f"{config.LLM_SERVICE_URL}/qa",
                    json={
                        "question": request.query,
                        "user_id": results["user_id"],
                        "context": context
                    }
                )
                
                if chat_response.status_code == 200:
                    results["results"]["chat"] = chat_response.json()
                else:
                    results["results"]["chat"] = {"error": "LLM service unavailable"}
                    
            except Exception as e:
                results["results"]["chat"] = {"error": str(e)}
    
    results["processing_time"] = time.time() - start_time
    return results

@app.post("/chat")
async def chat_endpoint(
    request: ChatRequest,
    token_data: dict = Depends(auth.verify_token)
):
    """Chat endpoint with context awareness"""
    
    user_id = request.user_id or token_data.get("user_id")
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        try:
            # First, search for relevant context
            search_context = None
            if user_id:
                search_response = await client.post(
                    f"{config.SEARCH_SERVICE_URL}/search",
                    json={
                        "query": request.message,
                        "user_id": user_id,
                        "limit": 3
                    }
                )
                
                if search_response.status_code == 200:
                    search_data = search_response.json()
                    if search_data.get("results"):
                        search_context = {"search_results": search_data["results"]}
            
            # Generate chat response
            chat_response = await client.post(
                f"{config.LLM_SERVICE_URL}/chat",
                json={
                    "message": request.message,
                    "conversation_id": request.conversation_id,
                    "user_id": user_id,
                    "context": search_context
                }
            )
            
            if chat_response.status_code == 200:
                return chat_response.json()
            else:
                raise HTTPException(status_code=500, detail="Chat service unavailable")
                
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.get("/services/status")
async def services_status():
    """Get detailed status of all services"""
    
    services = {
        "multimodal": config.MULTIMODAL_SERVICE_URL,
        "recommendation": config.RECOMMENDATION_SERVICE_URL,
        "search": config.SEARCH_SERVICE_URL,
        "llm": config.LLM_SERVICE_URL
    }
    
    status_details = {}
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        for service_name, service_url in services.items():
            try:
                # Get health status
                health_response = await client.get(f"{service_url}/health")
                
                # Try to get models/capabilities
                models_response = None
                try:
                    models_response = await client.get(f"{service_url}/models")
                except:
                    pass
                
                status_details[service_name] = {
                    "url": service_url,
                    "status": "healthy" if health_response.status_code == 200 else "unhealthy",
                    "response_time_ms": health_response.elapsed.total_seconds() * 1000,
                    "models": models_response.json() if models_response and models_response.status_code == 200 else None
                }
                
            except Exception as e:
                status_details[service_name] = {
                    "url": service_url,
                    "status": "unreachable",
                    "error": str(e)
                }
    
    return {
        "gateway_version": config.SERVICE_VERSION,
        "services": status_details,
        "timestamp": time.time()
    }

@app.get("/metrics")
async def get_metrics():
    """Get API Gateway metrics"""
    
    # In production, this would return actual metrics from monitoring system
    return {
        "requests_total": 0,
        "requests_per_second": 0.0,
        "average_response_time": 0.0,
        "error_rate": 0.0,
        "active_connections": 0,
        "uptime_seconds": 0
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app, 
        host=config.HOST, 
        port=config.PORT,
        log_level=config.LOG_LEVEL.lower()
    )
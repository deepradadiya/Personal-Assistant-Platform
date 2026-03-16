"""
Service proxy routes for API Gateway
"""

from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
import httpx
from typing import Optional, Dict, Any
from ..config import config
from ..middleware import auth

router = APIRouter(prefix="/api/v1", tags=["proxy"])

@router.post("/multimodal/process")
async def proxy_multimodal_process(
    file: UploadFile = File(...),
    task: str = Form("analyze"),
    user_id: Optional[int] = Form(None),
    token_data: dict = Depends(auth.verify_token)
):
    """Proxy request to multimodal service"""
    
    async with httpx.AsyncClient(timeout=config.UPLOAD_TIMEOUT) as client:
        try:
            files = {"file": (file.filename, await file.read(), file.content_type)}
            data = {"task": task, "user_id": user_id or token_data.get("user_id")}
            
            response = await client.post(
                f"{config.MULTIMODAL_SERVICE_URL}/upload-and-process",
                files=files,
                data=data
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Multimodal service error: {response.text}"
                )
                
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Multimodal service timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@router.post("/recommendations")
async def proxy_recommendations(
    user_id: Optional[int] = None,
    content_type: Optional[str] = None,
    limit: int = 10,
    token_data: dict = Depends(auth.verify_token)
):
    """Proxy request to recommendation service"""
    
    target_user_id = user_id or token_data.get("user_id")
    if not target_user_id:
        raise HTTPException(status_code=400, detail="User ID required")
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        try:
            response = await client.post(
                f"{config.RECOMMENDATION_SERVICE_URL}/recommend",
                json={
                    "user_id": target_user_id,
                    "content_type": content_type,
                    "limit": limit
                }
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Recommendation service error: {response.text}"
                )
                
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Recommendation service timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@router.post("/search")
async def proxy_search(
    query: str,
    content_type: Optional[str] = None,
    limit: int = 10,
    token_data: dict = Depends(auth.verify_token)
):
    """Proxy request to search service"""
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        try:
            response = await client.post(
                f"{config.SEARCH_SERVICE_URL}/search",
                json={
                    "query": query,
                    "content_type": content_type,
                    "user_id": token_data.get("user_id"),
                    "limit": limit
                }
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Search service error: {response.text}"
                )
                
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Search service timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@router.post("/chat")
async def proxy_chat(
    message: str,
    conversation_id: Optional[str] = None,
    context: Optional[Dict[str, Any]] = None,
    token_data: dict = Depends(auth.verify_token)
):
    """Proxy request to LLM service"""
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        try:
            response = await client.post(
                f"{config.LLM_SERVICE_URL}/chat",
                json={
                    "message": message,
                    "conversation_id": conversation_id,
                    "user_id": token_data.get("user_id"),
                    "context": context
                }
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"LLM service error: {response.text}"
                )
                
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="LLM service timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@router.post("/summarize")
async def proxy_summarize(
    text: str,
    max_length: Optional[int] = 150,
    style: Optional[str] = "concise",
    token_data: dict = Depends(auth.verify_token)
):
    """Proxy request to LLM service for summarization"""
    
    async with httpx.AsyncClient(timeout=config.SERVICE_TIMEOUT) as client:
        try:
            response = await client.post(
                f"{config.LLM_SERVICE_URL}/summarize",
                json={
                    "text": text,
                    "max_length": max_length,
                    "style": style
                }
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"LLM service error: {response.text}"
                )
                
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="LLM service timeout")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
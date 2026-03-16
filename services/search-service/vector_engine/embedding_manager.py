"""
Embedding Manager for Vector Search Service
Handles integration with multimodal service and embedding generation
"""

import asyncio
import aiohttp
import logging
from typing import List, Dict, Any, Optional, Union
from sqlalchemy.orm import Session
import json
import numpy as np
from datetime import datetime
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content

logger = logging.getLogger(__name__)

class EmbeddingManager:
    """
    Manages embedding generation and integration with multimodal service
    """
    
    def __init__(
        self,
        multimodal_service_url: str = "http://localhost:8001",
        batch_size: int = 32,
        timeout: int = 300
    ):
        self.multimodal_service_url = multimodal_service_url.rstrip('/')
        self.batch_size = batch_size
        self.timeout = timeout
        
        # Statistics
        self.stats = {
            "embeddings_generated": 0,
            "api_calls_made": 0,
            "errors_encountered": 0,
            "last_generation": None
        }
    
    async def generate_embedding_for_text(
        self,
        text: str,
        task: str = "embeddings"
    ) -> Optional[List[float]]:
        """Generate embedding for text using multimodal service"""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                url = f"{self.multimodal_service_url}/ai-engine/process-text"
                
                payload = {
                    "text": text,
                    "task": task
                }
                
                async with session.post(url, json=payload) as response:
                    if response.status == 200:
                        result = await response.json()
                        
                        # Extract embeddings from response
                        if "result" in result and "embeddings" in result["result"]:
                            embeddings = result["result"]["embeddings"]
                            if "sentence_transformer" in embeddings:
                                self.stats["embeddings_generated"] += 1
                                self.stats["api_calls_made"] += 1
                                self.stats["last_generation"] = datetime.now().isoformat()
                                return embeddings["sentence_transformer"]
                        
                        logger.warning(f"No embeddings found in response: {result}")
                        return None
                    else:
                        error_text = await response.text()
                        logger.error(f"Error from multimodal service: {response.status} - {error_text}")
                        self.stats["errors_encountered"] += 1
                        return None
                        
        except Exception as e:
            logger.error(f"Error generating embedding for text: {str(e)}")
            self.stats["errors_encountered"] += 1
            return None
    
    async def generate_embedding_for_content(
        self,
        content: Content,
        db: Session
    ) -> Optional[Dict[str, Any]]:
        """Generate embedding for a content item"""
        try:
            # Prepare text from content
            text_parts = []
            if content.title:
                text_parts.append(content.title)
            if content.description:
                text_parts.append(content.description)
            
            # Add metadata text if available
            if content.metadata:
                metadata = content.metadata if isinstance(content.metadata, dict) else json.loads(content.metadata)
                for key, value in metadata.items():
                    if isinstance(value, str) and len(value) > 0:
                        text_parts.append(f"{key}: {value}")
            
            text = " ".join(text_parts) if text_parts else f"content_{content.id}"
            
            # Generate embedding
            embedding = await self.generate_embedding_for_text(text)
            
            if embedding:
                # Store embedding in database
                content.embeddings = json.dumps(embedding)
                db.commit()
                
                return {
                    "content_id": content.id,
                    "embedding": embedding,
                    "metadata": {
                        "content_type": content.content_type,
                        "title": content.title,
                        "created_at": content.created_at.isoformat() if content.created_at else None,
                        "user_id": content.user_id
                    },
                    "text_processed": text[:200] + "..." if len(text) > 200 else text
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Error generating embedding for content {content.id}: {str(e)}")
            return None
    
    async def generate_embeddings_batch(
        self,
        contents: List[Content],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Generate embeddings for multiple content items in batch"""
        try:
            results = []
            
            # Process in batches to avoid overwhelming the service
            for i in range(0, len(contents), self.batch_size):
                batch = contents[i:i + self.batch_size]
                
                # Generate embeddings for batch
                batch_tasks = [
                    self.generate_embedding_for_content(content, db)
                    for content in batch
                ]
                
                batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                
                for result in batch_results:
                    if isinstance(result, Exception):
                        logger.error(f"Error in batch processing: {str(result)}")
                        continue
                    
                    if result:
                        results.append(result)
                
                # Small delay between batches
                if i + self.batch_size < len(contents):
                    await asyncio.sleep(0.1)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in batch embedding generation: {str(e)}")
            return []
    
    async def process_multimodal_content(
        self,
        content: Content,
        file_path: str,
        db: Session
    ) -> Optional[Dict[str, Any]]:
        """Process multimodal content (image, audio, video) to get embeddings"""
        try:
            # Determine the appropriate endpoint based on content type
            endpoint_map = {
                "image": "/ai-engine/process-image",
                "audio": "/ai-engine/process-audio", 
                "video": "/ai-engine/process-video"
            }
            
            endpoint = endpoint_map.get(content.content_type)
            if not endpoint:
                logger.warning(f"Unsupported content type for multimodal processing: {content.content_type}")
                return None
            
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout)) as session:
                url = f"{self.multimodal_service_url}{endpoint}"
                
                # Prepare file upload
                with open(file_path, 'rb') as f:
                    data = aiohttp.FormData()
                    data.add_field('file', f, filename=os.path.basename(file_path))
                    data.add_field('task', 'comprehensive')
                    
                    async with session.post(url, data=data) as response:
                        if response.status == 200:
                            result = await response.json()
                            
                            if "result" in result and "embeddings" in result["result"]:
                                embeddings = result["result"]["embeddings"]
                                
                                # Get the primary embedding (prefer CLIP for images, etc.)
                                primary_embedding = None
                                if content.content_type == "image":
                                    primary_embedding = embeddings.get("clip") or embeddings.get("vit")
                                elif content.content_type == "audio":
                                    primary_embedding = embeddings.get("text")  # From transcription
                                elif content.content_type == "video":
                                    # Use aggregated frame embeddings if available
                                    if "frames" in embeddings and embeddings["frames"]:
                                        # Average the frame embeddings
                                        frame_embeddings = [frame for frame in embeddings["frames"] if frame]
                                        if frame_embeddings:
                                            primary_embedding = np.mean(frame_embeddings, axis=0).tolist()
                                
                                if primary_embedding:
                                    # Store embedding in database
                                    content.embeddings = json.dumps(primary_embedding)
                                    
                                    # Store analysis results in metadata
                                    if "analysis" in result["result"]:
                                        existing_metadata = content.metadata or {}
                                        if isinstance(existing_metadata, str):
                                            existing_metadata = json.loads(existing_metadata)
                                        
                                        existing_metadata["ai_analysis"] = result["result"]["analysis"]
                                        existing_metadata["ai_summary"] = result["result"].get("summary", "")
                                        existing_metadata["detected_concepts"] = result["result"].get("detected_concepts", [])
                                        
                                        content.metadata = json.dumps(existing_metadata)
                                    
                                    db.commit()
                                    
                                    self.stats["embeddings_generated"] += 1
                                    self.stats["api_calls_made"] += 1
                                    self.stats["last_generation"] = datetime.now().isoformat()
                                    
                                    return {
                                        "content_id": content.id,
                                        "embedding": primary_embedding,
                                        "metadata": {
                                            "content_type": content.content_type,
                                            "title": content.title,
                                            "created_at": content.created_at.isoformat() if content.created_at else None,
                                            "user_id": content.user_id,
                                            "ai_analysis": result["result"].get("analysis", {}),
                                            "summary": result["result"].get("summary", "")
                                        }
                                    }
                        else:
                            error_text = await response.text()
                            logger.error(f"Error processing multimodal content: {response.status} - {error_text}")
                            self.stats["errors_encountered"] += 1
            
            return None
            
        except Exception as e:
            logger.error(f"Error processing multimodal content {content.id}: {str(e)}")
            self.stats["errors_encountered"] += 1
            return None
    
    async def extract_existing_embeddings(
        self,
        contents: List[Content]
    ) -> List[Dict[str, Any]]:
        """Extract existing embeddings from content items"""
        embeddings_data = []
        
        for content in contents:
            try:
                if content.embeddings:
                    # Parse embeddings
                    embeddings = content.embeddings
                    if isinstance(embeddings, str):
                        embeddings = json.loads(embeddings)
                    
                    if isinstance(embeddings, list) and len(embeddings) > 0:
                        embeddings_data.append({
                            "content_id": content.id,
                            "embedding": embeddings,
                            "metadata": {
                                "content_type": content.content_type,
                                "title": content.title,
                                "created_at": content.created_at.isoformat() if content.created_at else None,
                                "user_id": content.user_id
                            }
                        })
                        
            except Exception as e:
                logger.error(f"Error extracting embeddings for content {content.id}: {str(e)}")
                continue
        
        return embeddings_data
    
    async def generate_query_embedding(
        self,
        query: str
    ) -> Optional[List[float]]:
        """Generate embedding for a search query"""
        return await self.generate_embedding_for_text(query, task="embeddings")
    
    async def health_check(self) -> Dict[str, Any]:
        """Check if multimodal service is available"""
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                url = f"{self.multimodal_service_url}/health"
                
                async with session.get(url) as response:
                    if response.status == 200:
                        result = await response.json()
                        return {
                            "status": "healthy",
                            "multimodal_service": result,
                            "embedding_manager_stats": self.stats
                        }
                    else:
                        return {
                            "status": "unhealthy",
                            "error": f"Service returned {response.status}",
                            "embedding_manager_stats": self.stats
                        }
                        
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "embedding_manager_stats": self.stats
            }
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get embedding manager statistics"""
        return {
            "multimodal_service_url": self.multimodal_service_url,
            "batch_size": self.batch_size,
            "timeout": self.timeout,
            "stats": self.stats
        }
    
    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "embeddings_generated": 0,
            "api_calls_made": 0,
            "errors_encountered": 0,
            "last_generation": None
        }
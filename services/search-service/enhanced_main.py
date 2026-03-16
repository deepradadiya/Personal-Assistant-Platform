"""
Enhanced Vector Search Service with Advanced FAISS Integration
Comprehensive vector search with multimodal embedding support
"""

from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import sys
import os
import logging
import asyncio
from sqlalchemy.orm import Session

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.schemas import SearchRequest, SearchResponse
from shared.database import get_db
from shared.models import Content
from vector_engine.faiss_engine import FAISSVectorEngine
from vector_engine.embedding_manager import EmbeddingManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enhanced Vector Search Service",
    version="2.0.0",
    description="Advanced FAISS-based vector search with multimodal embedding support"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for API
class EmbeddingRequest(BaseModel):
    content_id: int
    embedding: List[float]
    metadata: Optional[Dict[str, Any]] = None

class BatchEmbeddingRequest(BaseModel):
    embeddings: List[EmbeddingRequest]

class SimilaritySearchRequest(BaseModel):
    query_embedding: List[float]
    k: int = 10
    content_type_filter: Optional[str] = None
    metadata_filters: Optional[Dict[str, Any]] = None

class TextSearchRequest(BaseModel):
    query: str
    k: int = 10
    content_type_filter: Optional[str] = None
    metadata_filters: Optional[Dict[str, Any]] = None

class SimilarContentRequest(BaseModel):
    content_id: int
    k: int = 10
    content_type_filter: Optional[str] = None

# Initialize engines
vector_engine = FAISSVectorEngine(
    embedding_dim=384,  # SentenceTransformer dimension
    index_type="hnsw",  # Fast approximate search
    index_path="/tmp/enhanced_faiss_index"
)

embedding_manager = EmbeddingManager(
    multimodal_service_url="http://localhost:8001"
)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    multimodal_health = await embedding_manager.health_check()
    vector_stats = await vector_engine.get_index_stats()
    
    return {
        "status": "healthy",
        "service": "enhanced-vector-search-service",
        "version": "2.0.0",
        "multimodal_service": multimodal_health,
        "vector_engine": vector_stats
    }
# Embedding Management Endpoints

@app.post("/embeddings/add")
async def add_embedding(request: EmbeddingRequest):
    """Add a single embedding to the vector index"""
    try:
        success = await vector_engine.add_embedding(
            content_id=request.content_id,
            embedding=request.embedding,
            metadata=request.metadata
        )
        
        if success:
            return {
                "status": "success",
                "content_id": request.content_id,
                "message": "Embedding added successfully"
            }
        else:
            raise HTTPException(status_code=400, detail="Failed to add embedding")
            
    except Exception as e:
        logger.error(f"Error adding embedding: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embeddings/batch")
async def add_embeddings_batch(request: BatchEmbeddingRequest):
    """Add multiple embeddings in batch"""
    try:
        embeddings_data = [
            {
                "content_id": emb.content_id,
                "embedding": emb.embedding,
                "metadata": emb.metadata
            }
            for emb in request.embeddings
        ]
        
        result = await vector_engine.add_embeddings_batch(embeddings_data)
        
        return {
            "status": "completed",
            "result": result
        }
        
    except Exception as e:
        logger.error(f"Error in batch embedding addition: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embeddings/generate/{content_id}")
async def generate_embedding_for_content(content_id: int, db: Session = Depends(get_db)):
    """Generate embedding for a specific content item using multimodal service"""
    try:
        # Get content from database
        content = db.query(Content).filter(Content.id == content_id).first()
        if not content:
            raise HTTPException(status_code=404, detail="Content not found")
        
        # Generate embedding
        embedding_data = await embedding_manager.generate_embedding_for_content(content, db)
        
        if not embedding_data:
            raise HTTPException(status_code=500, detail="Failed to generate embedding")
        
        # Add to vector index
        success = await vector_engine.add_embedding(
            content_id=embedding_data["content_id"],
            embedding=embedding_data["embedding"],
            metadata=embedding_data["metadata"]
        )
        
        if success:
            return {
                "status": "success",
                "content_id": content_id,
                "embedding_dimension": len(embedding_data["embedding"]),
                "text_processed": embedding_data["text_processed"]
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to add embedding to index")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating embedding for content {content_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embeddings/generate/batch")
async def generate_embeddings_batch(
    content_ids: List[int],
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Generate embeddings for multiple content items"""
    try:
        # Get contents from database
        contents = db.query(Content).filter(Content.id.in_(content_ids)).all()
        
        if not contents:
            raise HTTPException(status_code=404, detail="No content found")
        
        # Start background task for batch processing
        background_tasks.add_task(
            process_batch_embeddings,
            contents,
            db
        )
        
        return {
            "status": "started",
            "message": f"Batch processing started for {len(contents)} content items",
            "content_ids": [c.id for c in contents]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting batch embedding generation: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

async def process_batch_embeddings(contents: List[Content], db: Session):
    """Background task to process batch embeddings"""
    try:
        # Generate embeddings
        embeddings_data = await embedding_manager.generate_embeddings_batch(contents, db)
        
        if embeddings_data:
            # Add to vector index
            result = await vector_engine.add_embeddings_batch(embeddings_data)
            logger.info(f"Batch processing completed: {result}")
        
    except Exception as e:
        logger.error(f"Error in batch processing: {str(e)}")

# Search Endpoints

@app.post("/search/similarity")
async def similarity_search(request: SimilaritySearchRequest):
    """Search for similar content using embedding similarity"""
    try:
        results = await vector_engine.search_similar(
            query_embedding=request.query_embedding,
            k=request.k,
            content_type_filter=request.content_type_filter,
            metadata_filters=request.metadata_filters
        )
        
        return {
            "query_type": "similarity",
            "results": results,
            "total_results": len(results)
        }
        
    except Exception as e:
        logger.error(f"Error in similarity search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/text")
async def text_search(request: TextSearchRequest):
    """Search using text query (generates embedding automatically)"""
    try:
        # Generate embedding for query
        query_embedding = await embedding_manager.generate_query_embedding(request.query)
        
        if not query_embedding:
            raise HTTPException(status_code=500, detail="Failed to generate query embedding")
        
        # Perform similarity search
        results = await vector_engine.search_similar(
            query_embedding=query_embedding,
            k=request.k,
            content_type_filter=request.content_type_filter,
            metadata_filters=request.metadata_filters
        )
        
        return {
            "query": request.query,
            "query_type": "text",
            "results": results,
            "total_results": len(results)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in text search: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
@app.post("/search/similar")
async def find_similar_content(request: SimilarContentRequest, db: Session = Depends(get_db)):
    """Find content similar to a given content item"""
    try:
        # Verify content exists
        content = db.query(Content).filter(Content.id == request.content_id).first()
        if not content:
            raise HTTPException(status_code=404, detail="Content not found")
        
        # Find similar content
        results = await vector_engine.find_similar_to_content(
            content_id=request.content_id,
            k=request.k,
            content_type_filter=request.content_type_filter
        )
        
        return {
            "content_id": request.content_id,
            "similar_content": results,
            "total_results": len(results)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error finding similar content: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Index Management Endpoints

@app.post("/index/rebuild")
async def rebuild_index(background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Rebuild the entire vector index from database content"""
    try:
        # Get all content from database
        contents = db.query(Content).all()
        
        if not contents:
            return {
                "status": "completed",
                "message": "No content found to index"
            }
        
        # Start background task for index rebuild
        background_tasks.add_task(
            rebuild_index_task,
            contents,
            db
        )
        
        return {
            "status": "started",
            "message": f"Index rebuild started for {len(contents)} content items"
        }
        
    except Exception as e:
        logger.error(f"Error starting index rebuild: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

async def rebuild_index_task(contents: List[Content], db: Session):
    """Background task to rebuild the index"""
    try:
        # Extract existing embeddings
        existing_embeddings = await embedding_manager.extract_existing_embeddings(contents)
        
        # Generate missing embeddings
        contents_without_embeddings = [
            c for c in contents 
            if not c.embeddings or c.embeddings == "null"
        ]
        
        if contents_without_embeddings:
            logger.info(f"Generating embeddings for {len(contents_without_embeddings)} content items")
            new_embeddings = await embedding_manager.generate_embeddings_batch(
                contents_without_embeddings, db
            )
            existing_embeddings.extend(new_embeddings)
        
        # Rebuild index
        result = await vector_engine.rebuild_index(existing_embeddings)
        logger.info(f"Index rebuild completed: {result}")
        
    except Exception as e:
        logger.error(f"Error in index rebuild task: {str(e)}")

@app.post("/index/optimize")
async def optimize_index():
    """Optimize the vector index for better performance"""
    try:
        result = await vector_engine.optimize_index()
        return result
        
    except Exception as e:
        logger.error(f"Error optimizing index: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/index/stats")
async def get_index_stats():
    """Get comprehensive index statistics"""
    try:
        vector_stats = await vector_engine.get_index_stats()
        embedding_stats = await embedding_manager.get_stats()
        
        return {
            "vector_engine": vector_stats,
            "embedding_manager": embedding_stats
        }
        
    except Exception as e:
        logger.error(f"Error getting index stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/embeddings/{content_id}")
async def remove_embedding(content_id: int):
    """Remove an embedding from the index"""
    try:
        success = await vector_engine.remove_embedding(content_id)
        
        if success:
            return {
                "status": "success",
                "content_id": content_id,
                "message": "Embedding removed successfully"
            }
        else:
            raise HTTPException(status_code=404, detail="Content not found in index")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error removing embedding: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Multimodal Content Processing

@app.post("/multimodal/process")
async def process_multimodal_content(
    file: UploadFile = File(...),
    content_id: int = None,
    db: Session = Depends(get_db)
):
    """Process uploaded multimodal content and generate embeddings"""
    try:
        # Save uploaded file temporarily
        import tempfile
        import shutil
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file.filename.split('.')[-1]}") as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name
        
        try:
            # Get or create content record
            if content_id:
                content = db.query(Content).filter(Content.id == content_id).first()
                if not content:
                    raise HTTPException(status_code=404, detail="Content not found")
            else:
                # Create new content record
                content_type = "image"  # Default, should be determined from file
                if file.filename.lower().endswith(('.mp3', '.wav', '.flac', '.m4a')):
                    content_type = "audio"
                elif file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                    content_type = "video"
                
                content = Content(
                    title=file.filename,
                    content_type=content_type,
                    file_path=tmp_path,
                    user_id=1  # Default user, should come from auth
                )
                db.add(content)
                db.commit()
                db.refresh(content)
            
            # Process with multimodal service
            embedding_data = await embedding_manager.process_multimodal_content(
                content, tmp_path, db
            )
            
            if not embedding_data:
                raise HTTPException(status_code=500, detail="Failed to process multimodal content")
            
            # Add to vector index
            success = await vector_engine.add_embedding(
                content_id=embedding_data["content_id"],
                embedding=embedding_data["embedding"],
                metadata=embedding_data["metadata"]
            )
            
            if success:
                return {
                    "status": "success",
                    "content_id": content.id,
                    "content_type": content.content_type,
                    "embedding_dimension": len(embedding_data["embedding"]),
                    "metadata": embedding_data["metadata"]
                }
            else:
                raise HTTPException(status_code=500, detail="Failed to add embedding to index")
                
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing multimodal content: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
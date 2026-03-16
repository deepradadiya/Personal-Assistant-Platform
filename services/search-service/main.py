from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.schemas import SearchRequest, SearchResponse
from shared.database import get_db
from sqlalchemy.orm import Session
from search_engine.vector_search import VectorSearchEngine
from search_engine.text_search import TextSearchEngine
from search_engine.hybrid_search import HybridSearchEngine
import time

app = FastAPI(title="Search Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize search engines
vector_search = VectorSearchEngine()
text_search = TextSearchEngine()
hybrid_search = HybridSearchEngine(vector_search, text_search)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "search-service"}

@app.post("/search", response_model=SearchResponse)
async def search_content(request: SearchRequest, db: Session = Depends(get_db)):
    start_time = time.time()
    
    try:
        # Use hybrid search for best results
        results = await hybrid_search.search(
            query=request.query,
            content_type=request.content_type,
            user_id=request.user_id,
            limit=request.limit,
            db=db
        )
        
        search_time = time.time() - start_time
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            search_time=search_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/vector")
async def vector_search_only(request: SearchRequest, db: Session = Depends(get_db)):
    start_time = time.time()
    
    try:
        results = await vector_search.search(
            query=request.query,
            content_type=request.content_type,
            limit=request.limit,
            db=db
        )
        
        search_time = time.time() - start_time
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            search_time=search_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search/text")
async def text_search_only(request: SearchRequest, db: Session = Depends(get_db)):
    start_time = time.time()
    
    try:
        results = await text_search.search(
            query=request.query,
            content_type=request.content_type,
            limit=request.limit,
            db=db
        )
        
        search_time = time.time() - start_time
        
        return SearchResponse(
            query=request.query,
            results=results,
            total_results=len(results),
            search_time=search_time
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/index/rebuild")
async def rebuild_search_index(db: Session = Depends(get_db)):
    try:
        # Rebuild vector index
        vector_stats = await vector_search.rebuild_index(db)
        
        # Rebuild text index
        text_stats = await text_search.rebuild_index(db)
        
        return {
            "status": "index_rebuilt",
            "vector_index": vector_stats,
            "text_index": text_stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/similar/{content_id}")
async def find_similar_content(content_id: int, limit: int = 10, db: Session = Depends(get_db)):
    try:
        similar_content = await vector_search.find_similar(content_id, limit, db)
        
        return {
            "content_id": content_id,
            "similar_content": similar_content,
            "total_results": len(similar_content)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/index/stats")
async def get_index_statistics():
    try:
        vector_stats = await vector_search.get_index_stats()
        text_stats = await text_search.get_index_stats()
        
        return {
            "vector_index": vector_stats,
            "text_index": text_stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/embeddings/generate")
async def generate_embeddings(content_id: int, db: Session = Depends(get_db)):
    try:
        result = await vector_search.generate_embeddings_for_content(content_id, db)
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
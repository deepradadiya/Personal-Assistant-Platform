from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared.schemas import RecommendationRequest, RecommendationResponse
from shared.database import get_db
from shared.models import UserInteraction, Content, User
from sqlalchemy.orm import Session
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from models.hybrid_model import HybridRecommendationModel
from models.advanced_recommender import AdvancedRecommendationEngine
from models.real_time_recommender import RealTimeRecommendationEngine, UserEvent
try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    # Mock Redis for testing
    class MockRedis:
        def __init__(self, *args, **kwargs):
            self.data = {}
        def setex(self, key, ttl, value):
            self.data[key] = value
        def get(self, key):
            return self.data.get(key)
        def delete(self, key):
            self.data.pop(key, None)
        def scan_iter(self, match=None):
            if match:
                pattern = match.replace('*', '')
                return [k for k in self.data.keys() if pattern in k]
            return list(self.data.keys())
    redis = type('redis', (), {'Redis': MockRedis})

import json
import time
import torch
from datetime import datetime
from typing import Optional, Dict, Any, List

app = FastAPI(title="Recommendation Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Redis for caching
redis_client = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"), port=6379, decode_responses=True)

# Initialize recommendation models
cf_model = CollaborativeFilteringModel()
content_model = ContentBasedModel()
hybrid_model = HybridRecommendationModel(cf_model, content_model)

# Initialize advanced models
device = "cuda" if torch.cuda.is_available() else "cpu"
advanced_engine = AdvancedRecommendationEngine(redis_client, device)
realtime_engine = RealTimeRecommendationEngine(redis_client)

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "recommendation-service"}

@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest, db: Session = Depends(get_db)):
    try:
        # Check cache first
        cache_key = f"recommendations:{request.user_id}:{request.content_type}:{request.limit}"
        cached_result = redis_client.get(cache_key)
        
        if cached_result:
            cached_data = json.loads(cached_result)
            return RecommendationResponse(**cached_data)
        
        # Get real-time recommendations first
        realtime_recs = await realtime_engine.get_real_time_recommendations(
            user_id=request.user_id,
            limit=request.limit // 2
        )
        
        # Convert real-time recommendations to standard format
        realtime_formatted = []
        for rec in realtime_recs:
            content = db.query(Content).filter(Content.id == rec.content_id).first()
            if content:
                realtime_formatted.append({
                    'content_id': rec.content_id,
                    'title': content.title,
                    'content_type': content.content_type,
                    'score': rec.score,
                    'reason': rec.reason,
                    'model_source': rec.model_source
                })
        
        # Get traditional recommendations to fill remaining slots
        remaining_slots = request.limit - len(realtime_formatted)
        traditional_recs = []
        
        if remaining_slots > 0:
            # Try advanced models first
            try:
                advanced_recs = await advanced_engine.predict(
                    user_id=request.user_id,
                    item_ids=[c.id for c in db.query(Content).limit(100).all()]
                )
                
                # Convert to recommendation format
                content_scores = list(zip(
                    [c.id for c in db.query(Content).limit(100).all()],
                    advanced_recs
                ))
                content_scores.sort(key=lambda x: x[1], reverse=True)
                
                for content_id, score in content_scores[:remaining_slots]:
                    content = db.query(Content).filter(Content.id == content_id).first()
                    if content and content_id not in [r['content_id'] for r in realtime_formatted]:
                        traditional_recs.append({
                            'content_id': content_id,
                            'title': content.title,
                            'content_type': content.content_type,
                            'score': float(score),
                            'reason': 'deep_learning',
                            'model_source': 'advanced_engine'
                        })
                        
            except Exception as e:
                print(f"Advanced engine error: {e}")
                # Fallback to hybrid model
                hybrid_recs = await hybrid_model.recommend(
                    user_id=request.user_id,
                    content_type=request.content_type,
                    limit=remaining_slots,
                    db=db
                )
                traditional_recs = hybrid_recs
        
        # Combine recommendations
        all_recommendations = realtime_formatted + traditional_recs
        
        response = RecommendationResponse(
            user_id=request.user_id,
            recommendations=all_recommendations[:request.limit],
            model_version="hybrid-realtime-v2.0",
            timestamp=datetime.now()
        )
        
        # Cache the result for 10 minutes (shorter due to real-time nature)
        redis_client.setex(cache_key, 600, response.model_dump_json())
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_models(db: Session = Depends(get_db)):
    try:
        # Prepare training data for advanced models
        training_data = await advanced_engine.prepare_training_data(db)
        
        # Initialize advanced models
        await advanced_engine.initialize_models(
            num_users=training_data['num_users'],
            num_items=training_data['num_items']
        )
        
        # Train advanced models
        advanced_results = await advanced_engine.train_models(training_data)
        
        # Train traditional models
        cf_metrics = await cf_model.train(db)
        content_metrics = await content_model.train(db)
        
        # Update hybrid model weights
        await hybrid_model.update_weights(cf_metrics, content_metrics)
        
        return {
            "status": "training_completed",
            "advanced_models": advanced_results,
            "collaborative_filtering": cf_metrics,
            "content_based": content_metrics,
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/event")
async def record_user_event(
    user_id: int,
    content_id: int,
    event_type: str,
    rating: Optional[float] = None,
    duration: Optional[float] = None,
    context: Optional[Dict[str, Any]] = None
):
    """Record a real-time user event"""
    try:
        event = UserEvent(
            user_id=user_id,
            content_id=content_id,
            event_type=event_type,
            timestamp=time.time(),
            rating=rating,
            duration=duration,
            context=context
        )
        
        await realtime_engine.record_event(event)
        
        return {"status": "event_recorded", "timestamp": event.timestamp}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/realtime/recommendations/{user_id}")
async def get_realtime_recommendations(user_id: int, limit: int = 10):
    """Get real-time recommendations for a user"""
    try:
        recommendations = await realtime_engine.get_real_time_recommendations(
            user_id=user_id,
            limit=limit
        )
        
        return {
            "user_id": user_id,
            "recommendations": [
                {
                    "content_id": rec.content_id,
                    "score": rec.score,
                    "reason": rec.reason,
                    "model_source": rec.model_source,
                    "timestamp": rec.timestamp
                }
                for rec in recommendations
            ],
            "total_recommendations": len(recommendations)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/session/{user_id}")
async def get_user_session(user_id: int):
    """Get user's current session summary"""
    try:
        session_summary = await realtime_engine.get_user_session_summary(user_id)
        return session_summary
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats/realtime")
async def get_realtime_stats():
    """Get real-time system statistics"""
    try:
        stats = await realtime_engine.get_real_time_stats()
        return stats
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/advanced/info")
async def get_advanced_models_info():
    """Get information about advanced models"""
    try:
        info = await advanced_engine.get_model_info()
        return info
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/models/advanced/predict")
async def advanced_model_predict(
    user_id: int,
    content_ids: List[int],
    model_name: Optional[str] = None
):
    """Get predictions from advanced models"""
    try:
        predictions = await advanced_engine.predict(
            user_id=user_id,
            item_ids=content_ids,
            model_name=model_name
        )
        
        return {
            "user_id": user_id,
            "predictions": [
                {"content_id": cid, "score": score}
                for cid, score in zip(content_ids, predictions)
            ],
            "model_used": model_name or "ensemble"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/performance")
async def get_model_performance():
    return {
        "collaborative_filtering": await cf_model.get_metrics(),
        "content_based": await content_model.get_metrics(),
        "hybrid": await hybrid_model.get_metrics()
    }

@app.post("/feedback")
async def record_feedback(
    user_id: int,
    content_id: int,
    rating: float,
    interaction_type: str,
    db: Session = Depends(get_db)
):
    try:
        # Record user interaction for future training
        from shared.models import UserInteraction
        
        interaction = UserInteraction(
            user_id=user_id,
            content_id=content_id,
            interaction_type=interaction_type,
            rating=rating
        )
        
        db.add(interaction)
        db.commit()
        
        # Invalidate cache for this user
        pattern = f"recommendations:{user_id}:*"
        for key in redis_client.scan_iter(match=pattern):
            redis_client.delete(key)
        
        return {"status": "feedback_recorded"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/user/{user_id}/profile")
async def get_user_profile(user_id: int, db: Session = Depends(get_db)):
    try:
        profile = await hybrid_model.get_user_profile(user_id, db)
        return profile
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
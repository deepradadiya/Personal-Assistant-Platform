"""
Enhanced Recommendation Service with Two-Stage Neural System
Integrates the new two-stage recommendation engine with existing functionality
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Any, Optional
import logging
import asyncio
import json
from datetime import datetime
import sys
import os
from sqlalchemy.orm import Session

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import get_db
from engines.two_stage_recommender import TwoStageRecommender
from training.training_pipeline import TrainingPipeline
from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from models.hybrid_model import HybridRecommendationModel

# Mock Redis for development
class MockRedis:
    def __init__(self, *args, **kwargs):
        self.data = {}
    
    def setex(self, key, ttl, value):
        self.data[key] = value
    
    def get(self, key):
        return self.data.get(key)
    
    def delete(self, key):
        if key in self.data:
            del self.data[key]
    
    def scan_iter(self, match=None):
        for key in self.data.keys():
            if match is None or match in key:
                yield key

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Enhanced Recommendation Service API",
    description="Advanced two-stage recommendation system with neural networks and traditional algorithms",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Redis (mock for development)
redis_client = MockRedis()

# Pydantic models
class UserInteraction(BaseModel):
    content_id: int
    interaction_type: str = Field(..., description="Type of interaction (view, like, share, comment)")
    timestamp: Optional[datetime] = None
    rating: Optional[float] = Field(None, ge=1, le=5)
    duration: Optional[float] = Field(None, ge=0)

class RecommendationRequest(BaseModel):
    user_id: int
    user_interactions: List[UserInteraction] = Field(default_factory=list)
    algorithm: str = Field(default="two_stage", description="Algorithm to use (two_stage, collaborative, content_based, hybrid)")
    content_type_filter: Optional[str] = None
    num_recommendations: int = Field(default=10, ge=1, le=100)
    include_explanations: bool = Field(default=False)

class RecommendationResponse(BaseModel):
    user_id: int
    algorithm_used: str
    recommendations: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    generated_at: datetime

class TrainingRequest(BaseModel):
    algorithm: str = Field(default="two_stage", description="Algorithm to train")
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    config_override: Optional[Dict[str, Any]] = None

class TrainingResponse(BaseModel):
    status: str
    message: str
    training_id: Optional[str] = None

class UserEvent(BaseModel):
    user_id: int
    content_id: int
    event_type: str
    timestamp: Optional[datetime] = None
    metadata: Optional[Dict[str, Any]] = None

class FeedbackRequest(BaseModel):
    user_id: int
    content_id: int
    feedback_type: str = Field(..., description="Type of feedback (like, dislike, rating)")
    rating: Optional[float] = Field(None, ge=1, le=5)
    comment: Optional[str] = None

# Global model instances
two_stage_recommender = None
training_pipeline = None
collaborative_model = None
content_model = None
hybrid_model = None

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize all recommendation models"""
    global two_stage_recommender, training_pipeline, collaborative_model, content_model, hybrid_model
    
    try:
        # Initialize two-stage recommender
        two_stage_recommender = TwoStageRecommender(
            vector_search_url=os.getenv("VECTOR_SEARCH_URL", "http://localhost:8005"),
            candidate_pool_size=500,
            final_recommendations=20,
            model_save_path="models/"
        )
        
        # Initialize training pipeline
        training_pipeline = TrainingPipeline(
            model_save_path="models/",
            data_path="data/",
            config_path="config/training_config.json"
        )
        
        # Initialize traditional models
        collaborative_model = CollaborativeFilteringModel()
        content_model = ContentBasedModel()
        hybrid_model = HybridRecommendationModel()
        
        # Try to load existing models
        try:
            two_stage_recommender.load_models()
            logger.info("Two-stage models loaded successfully")
        except Exception as e:
            logger.warning(f"No pre-trained two-stage models found: {str(e)}")
        
        logger.info("Enhanced recommendation service started successfully")
        
    except Exception as e:
        logger.error(f"Error starting recommendation service: {str(e)}")
        raise

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "service": "enhanced-recommendation-api",
        "models_loaded": {
            "two_stage": two_stage_recommender is not None,
            "collaborative": collaborative_model is not None,
            "content_based": content_model is not None,
            "hybrid": hybrid_model is not None
        }
    }

# Main recommendation endpoint
@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(
    request: RecommendationRequest,
    db: Session = Depends(get_db)
):
    """Generate recommendations using specified algorithm"""
    
    try:
        # Convert Pydantic models to dictionaries
        user_interactions = [
            {
                "content_id": interaction.content_id,
                "interaction_type": interaction.interaction_type,
                "timestamp": interaction.timestamp or datetime.now(),
                "rating": interaction.rating,
                "duration": interaction.duration
            }
            for interaction in request.user_interactions
        ]
        
        recommendations = []
        algorithm_used = request.algorithm
        metadata = {}
        
        # Route to appropriate algorithm
        if request.algorithm == "two_stage":
            if not two_stage_recommender:
                raise HTTPException(status_code=503, detail="Two-stage recommender not available")
            
            recommendations = await two_stage_recommender.recommend(
                user_id=request.user_id,
                user_interactions=user_interactions,
                content_type_filter=request.content_type_filter,
                db=db
            )
            
            metadata = {
                "algorithm": "two_stage_neural",
                "stages": ["candidate_generation", "neural_ranking"],
                "candidate_pool_size": len(recommendations),
                "final_recommendations": min(len(recommendations), request.num_recommendations)
            }
            
        elif request.algorithm == "collaborative":
            if not collaborative_model:
                raise HTTPException(status_code=503, detail="Collaborative filtering model not available")
            
            recommendations = await collaborative_model.recommend(
                user_id=request.user_id,
                num_recommendations=request.num_recommendations,
                db=db
            )
            
            metadata = {
                "algorithm": "collaborative_filtering",
                "method": "matrix_factorization"
            }
            
        elif request.algorithm == "content_based":
            if not content_model:
                raise HTTPException(status_code=503, detail="Content-based model not available")
            
            recommendations = await content_model.recommend(
                user_id=request.user_id,
                num_recommendations=request.num_recommendations,
                content_type_filter=request.content_type_filter,
                db=db
            )
            
            metadata = {
                "algorithm": "content_based",
                "method": "tfidf_similarity"
            }
            
        elif request.algorithm == "hybrid":
            if not hybrid_model:
                raise HTTPException(status_code=503, detail="Hybrid model not available")
            
            recommendations = await hybrid_model.recommend(
                user_id=request.user_id,
                num_recommendations=request.num_recommendations,
                content_type_filter=request.content_type_filter,
                db=db
            )
            
            metadata = {
                "algorithm": "hybrid",
                "methods": ["collaborative", "content_based", "popularity"]
            }
            
        else:
            raise HTTPException(status_code=400, detail=f"Unknown algorithm: {request.algorithm}")
        
        # Limit to requested number
        recommendations = recommendations[:request.num_recommendations]
        
        # Add explanations if requested
        if request.include_explanations:
            recommendations = await _add_explanations(recommendations, user_interactions, algorithm_used)
        
        # Update metadata
        metadata.update({
            "user_interaction_count": len(user_interactions),
            "content_type_filter": request.content_type_filter,
            "include_explanations": request.include_explanations
        })
        
        return RecommendationResponse(
            user_id=request.user_id,
            algorithm_used=algorithm_used,
            recommendations=recommendations,
            metadata=metadata,
            generated_at=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Error generating recommendations for user {request.user_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")

# Training endpoint
@app.post("/train", response_model=TrainingResponse)
async def train_models(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Start model training for specified algorithm"""
    
    try:
        training_id = f"training_{request.algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if request.algorithm == "two_stage":
            if not training_pipeline:
                raise HTTPException(status_code=503, detail="Training pipeline not available")
            
            background_tasks.add_task(
                _run_two_stage_training,
                training_id,
                request.start_date,
                request.end_date,
                request.config_override,
                db
            )
            
        elif request.algorithm in ["collaborative", "content_based", "hybrid"]:
            background_tasks.add_task(
                _run_traditional_training,
                training_id,
                request.algorithm,
                db
            )
            
        else:
            raise HTTPException(status_code=400, detail=f"Unknown algorithm: {request.algorithm}")
        
        return TrainingResponse(
            status="started",
            message=f"Training started for {request.algorithm} algorithm",
            training_id=training_id
        )
        
    except Exception as e:
        logger.error(f"Error starting training: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error starting training: {str(e)}")

# Training status endpoint
@app.get("/train/status/{training_id}")
async def get_training_status(training_id: str):
    """Get training status"""
    
    status_file = f"models/{training_id}_status.json"
    
    try:
        if os.path.exists(status_file):
            with open(status_file, 'r') as f:
                status = json.load(f)
            return status
        else:
            return {
                "training_id": training_id,
                "status": "not_found",
                "message": "Training job not found"
            }
    except Exception as e:
        logger.error(f"Error getting training status: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting training status: {str(e)}")

# User event recording
@app.post("/events")
async def record_user_event(
    event: UserEvent,
    db: Session = Depends(get_db)
):
    """Record user interaction event"""
    
    try:
        # Store event in Redis for real-time processing
        event_key = f"event:{event.user_id}:{event.content_id}:{datetime.now().timestamp()}"
        event_data = {
            "user_id": event.user_id,
            "content_id": event.content_id,
            "event_type": event.event_type,
            "timestamp": (event.timestamp or datetime.now()).isoformat(),
            "metadata": event.metadata or {}
        }
        
        redis_client.setex(event_key, 3600, json.dumps(event_data))  # Store for 1 hour
        
        # Update real-time user session
        session_key = f"session:{event.user_id}"
        session_data = redis_client.get(session_key)
        
        if session_data:
            session = json.loads(session_data)
        else:
            session = {
                "user_id": event.user_id,
                "events": [],
                "started_at": datetime.now().isoformat()
            }
        
        session["events"].append(event_data)
        session["last_activity"] = datetime.now().isoformat()
        
        redis_client.setex(session_key, 3600, json.dumps(session))
        
        return {
            "status": "recorded",
            "event_id": event_key,
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error recording user event: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error recording event: {str(e)}")

# Real-time recommendations
@app.get("/realtime/{user_id}")
async def get_realtime_recommendations(user_id: int, limit: int = 10):
    """Get real-time recommendations based on current session"""
    
    try:
        # Get current user session
        session_key = f"session:{user_id}"
        session_data = redis_client.get(session_key)
        
        if not session_data:
            return {
                "user_id": user_id,
                "recommendations": [],
                "message": "No active session found"
            }
        
        session = json.loads(session_data)
        recent_events = session.get("events", [])
        
        # Convert recent events to interactions format
        user_interactions = []
        for event in recent_events[-10:]:  # Last 10 events
            interaction = {
                "content_id": event["content_id"],
                "interaction_type": event["event_type"],
                "timestamp": datetime.fromisoformat(event["timestamp"]),
                "rating": event.get("metadata", {}).get("rating"),
                "duration": event.get("metadata", {}).get("duration")
            }
            user_interactions.append(interaction)
        
        # Generate recommendations using two-stage system
        if two_stage_recommender:
            recommendations = await two_stage_recommender.recommend(
                user_id=user_id,
                user_interactions=user_interactions,
                content_type_filter=None,
                db=None  # Mock for real-time
            )
        else:
            recommendations = []
        
        return {
            "user_id": user_id,
            "recommendations": recommendations[:limit],
            "session_events": len(recent_events),
            "generated_at": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error getting real-time recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting real-time recommendations: {str(e)}")

# User feedback
@app.post("/feedback")
async def record_feedback(
    feedback: FeedbackRequest,
    db: Session = Depends(get_db)
):
    """Record user feedback on recommendations"""
    
    try:
        # Store feedback for model improvement
        feedback_key = f"feedback:{feedback.user_id}:{feedback.content_id}:{datetime.now().timestamp()}"
        feedback_data = {
            "user_id": feedback.user_id,
            "content_id": feedback.content_id,
            "feedback_type": feedback.feedback_type,
            "rating": feedback.rating,
            "comment": feedback.comment,
            "timestamp": datetime.now().isoformat()
        }
        
        redis_client.setex(feedback_key, 86400, json.dumps(feedback_data))  # Store for 24 hours
        
        return {
            "status": "recorded",
            "feedback_id": feedback_key,
            "message": "Feedback recorded successfully"
        }
        
    except Exception as e:
        logger.error(f"Error recording feedback: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error recording feedback: {str(e)}")

# Model comparison endpoint
@app.get("/compare/{user_id}")
async def compare_algorithms(
    user_id: int,
    db: Session = Depends(get_db)
):
    """Compare recommendations from different algorithms"""
    
    try:
        # Get user interactions (simplified)
        user_interactions = []
        
        algorithms = ["two_stage", "collaborative", "content_based", "hybrid"]
        comparison_results = {}
        
        for algorithm in algorithms:
            try:
                request = RecommendationRequest(
                    user_id=user_id,
                    user_interactions=[],
                    algorithm=algorithm,
                    num_recommendations=5
                )
                
                response = await get_recommendations(request, db)
                comparison_results[algorithm] = {
                    "recommendations": response.recommendations,
                    "metadata": response.metadata
                }
                
            except Exception as e:
                comparison_results[algorithm] = {
                    "error": str(e),
                    "recommendations": []
                }
        
        return {
            "user_id": user_id,
            "algorithm_comparison": comparison_results,
            "generated_at": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error comparing algorithms: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error comparing algorithms: {str(e)}")

# System statistics
@app.get("/stats")
async def get_system_stats():
    """Get system statistics"""
    
    try:
        # Count events and sessions in Redis
        event_count = len(list(redis_client.scan_iter(match="event:*")))
        session_count = len(list(redis_client.scan_iter(match="session:*")))
        feedback_count = len(list(redis_client.scan_iter(match="feedback:*")))
        
        return {
            "active_events": event_count,
            "active_sessions": session_count,
            "feedback_count": feedback_count,
            "models_available": {
                "two_stage": two_stage_recommender is not None,
                "collaborative": collaborative_model is not None,
                "content_based": content_model is not None,
                "hybrid": hybrid_model is not None
            },
            "timestamp": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error getting system stats: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting system stats: {str(e)}")

# Helper functions
async def _add_explanations(
    recommendations: List[Dict[str, Any]],
    user_interactions: List[Dict[str, Any]],
    algorithm: str
) -> List[Dict[str, Any]]:
    """Add explanations to recommendations"""
    
    for rec in recommendations:
        explanation = []
        
        if algorithm == "two_stage":
            strategy = rec.get('strategy', 'unknown')
            if strategy == 'embedding_similarity':
                explanation.append("Based on content you've interacted with")
            elif strategy == 'collaborative_filtering':
                explanation.append("Users with similar tastes also liked this")
            elif strategy == 'content_based':
                explanation.append("Matches your content preferences")
            
            score = rec.get('final_score', rec.get('score', 0))
            if score > 0.8:
                explanation.append("Highly recommended for you")
                
        elif algorithm == "collaborative":
            explanation.append("Recommended based on users with similar preferences")
            
        elif algorithm == "content_based":
            explanation.append("Matches your content interests")
            
        elif algorithm == "hybrid":
            explanation.append("Combines multiple recommendation strategies")
        
        rec['explanation'] = "; ".join(explanation) if explanation else "Recommended for you"
    
    return recommendations

async def _run_two_stage_training(
    training_id: str,
    start_date: Optional[datetime],
    end_date: Optional[datetime],
    config_override: Optional[Dict[str, Any]],
    db: Session
):
    """Background task for two-stage model training"""
    global training_pipeline, two_stage_recommender
    
    status_file = f"models/{training_id}_status.json"
    
    try:
        # Update status
        status = {
            "training_id": training_id,
            "algorithm": "two_stage",
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "progress": 0
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        # Run training pipeline
        results = await training_pipeline.run_full_pipeline(
            db, start_date, end_date
        )
        
        # Reload models in recommender
        two_stage_recommender.load_models()
        
        # Update final status
        status.update({
            "status": "completed",
            "completed_at": datetime.now().isoformat(),
            "progress": 100,
            "results": results
        })
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2, default=str)
        
        logger.info(f"Two-stage training {training_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Two-stage training {training_id} failed: {str(e)}")
        
        status = {
            "training_id": training_id,
            "algorithm": "two_stage",
            "status": "failed",
            "error": str(e),
            "failed_at": datetime.now().isoformat()
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)

async def _run_traditional_training(
    training_id: str,
    algorithm: str,
    db: Session
):
    """Background task for traditional model training"""
    global collaborative_model, content_model, hybrid_model
    
    status_file = f"models/{training_id}_status.json"
    
    try:
        # Update status
        status = {
            "training_id": training_id,
            "algorithm": algorithm,
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "progress": 0
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        # Train appropriate model
        if algorithm == "collaborative" and collaborative_model:
            await collaborative_model.train(db)
        elif algorithm == "content_based" and content_model:
            await content_model.train(db)
        elif algorithm == "hybrid" and hybrid_model:
            await hybrid_model.train(db)
        
        # Update final status
        status.update({
            "status": "completed",
            "completed_at": datetime.now().isoformat(),
            "progress": 100
        })
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)
        
        logger.info(f"{algorithm} training {training_id} completed successfully")
        
    except Exception as e:
        logger.error(f"{algorithm} training {training_id} failed: {str(e)}")
        
        status = {
            "training_id": training_id,
            "algorithm": algorithm,
            "status": "failed",
            "error": str(e),
            "failed_at": datetime.now().isoformat()
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
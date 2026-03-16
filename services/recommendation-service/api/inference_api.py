"""
Inference API for Two-Stage Recommendation System
Provides REST endpoints for generating recommendations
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
from ..engines.two_stage_recommender import TwoStageRecommender
from ..training.training_pipeline import TrainingPipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Two-Stage Recommendation API",
    description="Advanced recommendation system with candidate generation and ranking",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global recommender instance
recommender = None
training_pipeline = None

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
    content_type_filter: Optional[str] = None
    num_recommendations: int = Field(default=20, ge=1, le=100)
    include_explanations: bool = Field(default=False)

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    generated_at: datetime

class TrainingRequest(BaseModel):
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    config_override: Optional[Dict[str, Any]] = None

class TrainingResponse(BaseModel):
    status: str
    message: str
    training_id: Optional[str] = None

class ModelStatus(BaseModel):
    two_tower_loaded: bool
    ranking_loaded: bool
    last_trained: Optional[datetime] = None
    model_version: Optional[str] = None

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the recommendation system"""
    global recommender, training_pipeline
    
    try:
        # Initialize recommender
        recommender = TwoStageRecommender(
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
        
        # Try to load existing models
        try:
            recommender.load_models()
            logger.info("Pre-trained models loaded successfully")
        except Exception as e:
            logger.warning(f"No pre-trained models found: {str(e)}")
        
        logger.info("Recommendation API started successfully")
        
    except Exception as e:
        logger.error(f"Error starting recommendation API: {str(e)}")
        raise

# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now(),
        "service": "two-stage-recommendation-api"
    }

# Model status endpoint
@app.get("/status", response_model=ModelStatus)
async def get_model_status():
    """Get current model status"""
    global recommender
    
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    return ModelStatus(
        two_tower_loaded=recommender.two_tower_model is not None,
        ranking_loaded=recommender.ranking_model is not None,
        last_trained=None,  # Would track this in production
        model_version="1.0.0"
    )

# Main recommendation endpoint
@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(
    request: RecommendationRequest,
    db: Session = Depends(get_db)
):
    """Generate recommendations for a user"""
    global recommender
    
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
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
        
        # Generate recommendations
        recommendations = await recommender.recommend(
            user_id=request.user_id,
            user_interactions=user_interactions,
            content_type_filter=request.content_type_filter,
            db=db
        )
        
        # Limit to requested number
        recommendations = recommendations[:request.num_recommendations]
        
        # Add explanations if requested
        if request.include_explanations:
            recommendations = await _add_explanations(recommendations, user_interactions)
        
        # Prepare metadata
        metadata = {
            "total_candidates_generated": len(recommendations),
            "final_recommendations": len(recommendations),
            "content_type_filter": request.content_type_filter,
            "user_interaction_count": len(user_interactions),
            "generation_method": "two_stage_neural"
        }
        
        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            metadata=metadata,
            generated_at=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Error generating recommendations for user {request.user_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating recommendations: {str(e)}")

# Batch recommendation endpoint
@app.post("/recommend/batch")
async def get_batch_recommendations(
    requests: List[RecommendationRequest],
    db: Session = Depends(get_db)
):
    """Generate recommendations for multiple users"""
    global recommender
    
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    if len(requests) > 100:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 100 users")
    
    try:
        results = []
        
        # Process requests concurrently
        tasks = [
            get_recommendations(request, db)
            for request in requests
        ]
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                results.append({
                    "user_id": requests[i].user_id,
                    "error": str(response),
                    "recommendations": []
                })
            else:
                results.append(response.dict())
        
        return {
            "batch_results": results,
            "processed_count": len(results),
            "success_count": sum(1 for r in results if "error" not in r),
            "generated_at": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error in batch recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error in batch processing: {str(e)}")

# Training endpoint
@app.post("/train", response_model=TrainingResponse)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Start model training"""
    global training_pipeline
    
    if not training_pipeline:
        raise HTTPException(status_code=503, detail="Training pipeline not initialized")
    
    try:
        # Generate training ID
        training_id = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Start training in background
        background_tasks.add_task(
            _run_training_task,
            training_id,
            request.start_date,
            request.end_date,
            request.config_override,
            db
        )
        
        return TrainingResponse(
            status="started",
            message="Training started successfully",
            training_id=training_id
        )
        
    except Exception as e:
        logger.error(f"Error starting training: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error starting training: {str(e)}")

# Training status endpoint
@app.get("/train/status/{training_id}")
async def get_training_status(training_id: str):
    """Get training status"""
    
    # In production, this would check a job queue or database
    # For now, return a simple status
    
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

# Similar items endpoint
@app.get("/similar/{content_id}")
async def get_similar_items(
    content_id: int,
    limit: int = 20,
    content_type_filter: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """Get similar items to a given content item"""
    global recommender
    
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    try:
        # Use candidate generator to find similar items
        similar_items = await recommender.candidate_generator._find_similar_content_via_api(
            content_id, content_type_filter
        )
        
        return {
            "content_id": content_id,
            "similar_items": similar_items[:limit],
            "total_found": len(similar_items),
            "generated_at": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error finding similar items for content {content_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error finding similar items: {str(e)}")

# User profile endpoint
@app.get("/user/{user_id}/profile")
async def get_user_profile(
    user_id: int,
    db: Session = Depends(get_db)
):
    """Get user profile and preferences"""
    global recommender
    
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    try:
        # Get user interactions (simplified)
        user_interactions = []  # Would query from database
        
        # Extract user features
        user_features = recommender.feature_engineer.extract_user_features(
            user_id, user_interactions, db
        )
        
        return {
            "user_id": user_id,
            "profile": user_features,
            "interaction_count": len(user_interactions),
            "generated_at": datetime.now()
        }
        
    except Exception as e:
        logger.error(f"Error getting user profile for user {user_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error getting user profile: {str(e)}")

# Helper functions
async def _add_explanations(
    recommendations: List[Dict[str, Any]],
    user_interactions: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Add explanations to recommendations"""
    
    for rec in recommendations:
        explanation = []
        
        # Add strategy-based explanation
        strategy = rec.get('strategy', 'unknown')
        if strategy == 'embedding_similarity':
            explanation.append("Based on content you've interacted with")
        elif strategy == 'collaborative_filtering':
            explanation.append("Users with similar tastes also liked this")
        elif strategy == 'content_based':
            explanation.append("Matches your content preferences")
        elif strategy == 'popularity_based':
            explanation.append("Popular content you might enjoy")
        
        # Add score-based explanation
        score = rec.get('final_score', rec.get('score', 0))
        if score > 0.8:
            explanation.append("Highly recommended for you")
        elif score > 0.6:
            explanation.append("Good match for your interests")
        
        rec['explanation'] = "; ".join(explanation)
    
    return recommendations

async def _run_training_task(
    training_id: str,
    start_date: Optional[datetime],
    end_date: Optional[datetime],
    config_override: Optional[Dict[str, Any]],
    db: Session
):
    """Background task for model training"""
    global training_pipeline, recommender
    
    status_file = f"models/{training_id}_status.json"
    
    try:
        # Update status
        status = {
            "training_id": training_id,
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
        recommender.load_models()
        
        # Update final status
        status.update({
            "status": "completed",
            "completed_at": datetime.now().isoformat(),
            "progress": 100,
            "results": results
        })
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2, default=str)
        
        logger.info(f"Training {training_id} completed successfully")
        
    except Exception as e:
        logger.error(f"Training {training_id} failed: {str(e)}")
        
        # Update error status
        status = {
            "training_id": training_id,
            "status": "failed",
            "error": str(e),
            "failed_at": datetime.now().isoformat()
        }
        
        with open(status_file, 'w') as f:
            json.dump(status, f, indent=2)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8006)
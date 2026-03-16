"""
FastAPI Inference Service
Serves ML models with versioned APIs and health monitoring
"""

import logging
import time
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
from contextlib import asynccontextmanager

from model_loader import get_model_loader, MLflowModelLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API
class PredictionRequest(BaseModel):
    data: Union[List[List[float]], List[Dict[str, Any]], Dict[str, Any]]
    features: Optional[List[str]] = None
    model_version: Optional[str] = None
    return_probabilities: bool = False
    
    class Config:
        schema_extra = {
            "example": {
                "data": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                "features": ["feature1", "feature2", "feature3"],
                "model_version": "1",
                "return_probabilities": False
            }
        }

class PredictionResponse(BaseModel):
    predictions: List[Union[float, int, str]]
    probabilities: Optional[List[List[float]]] = None
    model_info: Dict[str, Any]
    prediction_id: str
    timestamp: str
    processing_time_ms: float

class BatchPredictionRequest(BaseModel):
    requests: List[PredictionRequest]
    batch_id: Optional[str] = None

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    batch_id: str
    total_processing_time_ms: float
    timestamp: str

class ModelInfo(BaseModel):
    name: str
    version: str
    stage: str
    status: str
    description: Optional[str]
    tags: Dict[str, str]
    metrics: Dict[str, float]
    params: Dict[str, Any]
    loaded_at: str

class HealthResponse(BaseModel):
    status: str
    model_name: str
    model_version: str
    uptime_seconds: float
    total_predictions: int
    avg_response_time_ms: float
    cache_stats: Dict[str, Any]
    timestamp: str

class InferenceService:
    """Main inference service class"""
    
    def __init__(self, model_name: str, default_version: str = None, 
                 default_stage: str = "Production"):
        self.model_name = model_name
        self.default_version = default_version
        self.default_stage = default_stage
        self.model_loader = get_model_loader()
        self.current_model = None
        self.start_time = time.time()
        self.prediction_count = 0
        self.total_response_time = 0.0
        
        # Load initial model
        self._load_initial_model()
    
    def _load_initial_model(self):
        """Load the initial model"""
        try:
            if self.default_version:
                self.current_model = self.model_loader.load_model(
                    self.model_name, version=self.default_version
                )
            else:
                self.current_model = self.model_loader.load_model(
                    self.model_name, stage=self.default_stage
                )
            logger.info(f"Loaded initial model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load initial model: {str(e)}")
            raise
    
    def get_model(self, version: str = None) -> Dict[str, Any]:
        """Get model for inference"""
        if version and version != self.current_model['metadata']['version']:
            # Load specific version
            return self.model_loader.load_model(self.model_name, version=version)
        return self.current_model
    
    def predict(self, request: PredictionRequest) -> PredictionResponse:
        """Make predictions"""
        start_time = time.time()
        prediction_id = str(uuid.uuid4())
        
        try:
            # Get model
            model_package = self.get_model(request.model_version)
            model = model_package['model']
            model_info = model_package['metadata']
            
            # Prepare input data
            input_data = self._prepare_input_data(request.data, request.features)
            
            # Make prediction
            predictions = model.predict(input_data)
            
            # Convert predictions to list
            if isinstance(predictions, np.ndarray):
                predictions = predictions.tolist()
            elif not isinstance(predictions, list):
                predictions = [predictions]
            
            # Get probabilities if requested and available
            probabilities = None
            if request.return_probabilities:
                try:
                    if hasattr(model, 'predict_proba'):
                        proba = model.predict_proba(input_data)
                        if isinstance(proba, np.ndarray):
                            probabilities = proba.tolist()
                except Exception as e:
                    logger.warning(f"Could not get probabilities: {str(e)}")
            
            processing_time = (time.time() - start_time) * 1000
            
            # Update statistics
            self.prediction_count += 1
            self.total_response_time += processing_time
            
            return PredictionResponse(
                predictions=predictions,
                probabilities=probabilities,
                model_info={
                    'name': model_info['model_name'],
                    'version': model_info['version'],
                    'stage': model_info['stage'],
                    'run_id': model_info['run_id']
                },
                prediction_id=prediction_id,
                timestamp=datetime.now().isoformat(),
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise HTTPException(status_code=500, detail=str(e))
    
    def batch_predict(self, request: BatchPredictionRequest) -> BatchPredictionResponse:
        """Make batch predictions"""
        start_time = time.time()
        batch_id = request.batch_id or str(uuid.uuid4())
        
        predictions = []
        for req in request.requests:
            try:
                pred = self.predict(req)
                predictions.append(pred)
            except Exception as e:
                logger.error(f"Batch prediction failed for request: {str(e)}")
                # Continue with other predictions
                continue
        
        total_time = (time.time() - start_time) * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            batch_id=batch_id,
            total_processing_time_ms=total_time,
            timestamp=datetime.now().isoformat()
        )
    
    def _prepare_input_data(self, data: Union[List, Dict], features: List[str] = None):
        """Prepare input data for model"""
        if isinstance(data, dict):
            # Single record as dictionary
            if features:
                df = pd.DataFrame([data])[features]
            else:
                df = pd.DataFrame([data])
            return df
        elif isinstance(data, list):
            if len(data) > 0 and isinstance(data[0], dict):
                # List of dictionaries
                df = pd.DataFrame(data)
                if features:
                    df = df[features]
                return df
            else:
                # List of lists (numeric data)
                if features:
                    df = pd.DataFrame(data, columns=features)
                else:
                    df = pd.DataFrame(data)
                return df
        else:
            raise ValueError("Invalid data format")
    
    def reload_model(self, version: str = None, stage: str = None):
        """Reload model with new version or stage"""
        try:
            if version:
                new_model = self.model_loader.load_model(self.model_name, version=version)
            elif stage:
                new_model = self.model_loader.load_model(self.model_name, stage=stage)
            else:
                # Reload current model
                cache_key = self.current_model['cache_key']
                new_model = self.model_loader.reload_model(cache_key)
            
            self.current_model = new_model
            logger.info(f"Model reloaded: {self.model_name} v{new_model['metadata']['version']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reload model: {str(e)}")
            return False
    
    def get_model_info(self) -> ModelInfo:
        """Get current model information"""
        metadata = self.current_model['metadata']
        return ModelInfo(
            name=metadata['model_name'],
            version=metadata['version'],
            stage=metadata['stage'],
            status=metadata['status'],
            description=metadata.get('description'),
            tags=metadata.get('tags', {}),
            metrics=metadata.get('metrics', {}),
            params=metadata.get('params', {}),
            loaded_at=self.current_model['loaded_at']
        )
    
    def get_health(self) -> HealthResponse:
        """Get service health information"""
        uptime = time.time() - self.start_time
        avg_response_time = (self.total_response_time / self.prediction_count 
                           if self.prediction_count > 0 else 0.0)
        
        return HealthResponse(
            status="healthy",
            model_name=self.model_name,
            model_version=self.current_model['metadata']['version'],
            uptime_seconds=uptime,
            total_predictions=self.prediction_count,
            avg_response_time_ms=avg_response_time,
            cache_stats=self.model_loader.get_cache_stats(),
            timestamp=datetime.now().isoformat()
        )

# Global service instance
service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global service
    
    # Startup
    model_name = os.getenv("MODEL_NAME", "default_model")
    model_version = os.getenv("MODEL_VERSION")
    model_stage = os.getenv("MODEL_STAGE", "Production")
    
    logger.info(f"Starting inference service for model: {model_name}")
    service = InferenceService(model_name, model_version, model_stage)
    
    yield
    
    # Shutdown
    logger.info("Shutting down inference service")

# Create FastAPI app
app = FastAPI(
    title="ML Model Inference Service",
    description="FastAPI service for ML model inference with MLflow integration",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Routes
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "ML Model Inference Service",
        "model": service.model_name if service else "Not loaded",
        "version": "1.0.0",
        "status": "healthy"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return service.get_health()

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get current model information"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return service.get_model_info()

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make predictions"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return service.predict(request)

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def batch_predict(request: BatchPredictionRequest):
    """Make batch predictions"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    return service.batch_predict(request)

@app.post("/model/reload")
async def reload_model(version: Optional[str] = None, stage: Optional[str] = None):
    """Reload model with new version or stage"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    success = service.reload_model(version, stage)
    if success:
        return {"message": "Model reloaded successfully", "timestamp": datetime.now().isoformat()}
    else:
        raise HTTPException(status_code=500, detail="Failed to reload model")

@app.get("/models")
async def list_models():
    """List all available models"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    models = service.model_loader.list_models()
    return {"models": models, "timestamp": datetime.now().isoformat()}

@app.get("/models/{model_name}/versions")
async def get_model_versions(model_name: str):
    """Get all versions of a specific model"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    versions = service.model_loader.get_model_versions(model_name)
    return {"model_name": model_name, "versions": versions, "timestamp": datetime.now().isoformat()}

@app.get("/cache/stats")
async def get_cache_stats():
    """Get model cache statistics"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    return service.model_loader.get_cache_stats()

@app.post("/cache/clear")
async def clear_cache():
    """Clear model cache"""
    if not service:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    service.model_loader.clear_cache()
    return {"message": "Cache cleared", "timestamp": datetime.now().isoformat()}

# Versioned API endpoints
@app.post("/v1/predict", response_model=PredictionResponse)
async def predict_v1(request: PredictionRequest):
    """Version 1 prediction endpoint"""
    return await predict(request)

@app.post("/v2/predict", response_model=PredictionResponse)
async def predict_v2(request: PredictionRequest):
    """Version 2 prediction endpoint with enhanced features"""
    # V2 could include additional features like:
    # - Enhanced input validation
    # - Different response format
    # - Additional metadata
    return await predict(request)

if __name__ == "__main__":
    import os
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    
    uvicorn.run(
        "inference_service:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )
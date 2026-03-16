"""
Model Serving API
FastAPI application for serving ML models from MLflow Model Registry
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import logging
import os
from datetime import datetime
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="ML Model Serving API",
    description="API for serving ML models from MLflow Model Registry",
    version="1.0.0"
)

# MLflow configuration
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient()

# Global model cache
model_cache = {}

# Pydantic models for API
class PredictionRequest(BaseModel):
    data: List[List[float]]
    features: Optional[List[str]] = None

class PredictionResponse(BaseModel):
    predictions: List[float]
    model_name: str
    model_version: str
    prediction_timestamp: str

class ModelInfo(BaseModel):
    name: str
    version: str
    stage: str
    status: str
    description: Optional[str]
    tags: Dict[str, str]

class HealthResponse(BaseModel):
    status: str
    mlflow_uri: str
    timestamp: str

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "ML Model Serving API",
        "version": "1.0.0",
        "mlflow_uri": MLFLOW_TRACKING_URI
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        # Test MLflow connection
        client.list_registered_models()
        status = "healthy"
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        status = "unhealthy"
    
    return HealthResponse(
        status=status,
        mlflow_uri=MLFLOW_TRACKING_URI,
        timestamp=datetime.now().isoformat()
    )

@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """List all registered models"""
    try:
        models = client.list_registered_models()
        model_list = []
        
        for model in models:
            for version in model.latest_versions:
                model_info = ModelInfo(
                    name=model.name,
                    version=version.version,
                    stage=version.current_stage,
                    status=version.status,
                    description=version.description,
                    tags=dict(version.tags) if version.tags else {}
                )
                model_list.append(model_info)
        
        return model_list
        
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{model_name}", response_model=List[ModelInfo])
async def get_model_versions(model_name: str):
    """Get all versions of a specific model"""
    try:
        versions = client.get_latest_versions(model_name)
        model_list = []
        
        for version in versions:
            model_info = ModelInfo(
                name=model_name,
                version=version.version,
                stage=version.current_stage,
                status=version.status,
                description=version.description,
                tags=dict(version.tags) if version.tags else {}
            )
            model_list.append(model_info)
        
        return model_list
        
    except Exception as e:
        logger.error(f"Error getting model versions: {str(e)}")
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")

def load_model_from_registry(model_name: str, version: str = None, stage: str = None):
    """Load model from MLflow Model Registry"""
    try:
        # Create cache key
        cache_key = f"{model_name}_{version or stage}"
        
        # Check cache first
        if cache_key in model_cache:
            logger.info(f"Loading model from cache: {cache_key}")
            return model_cache[cache_key]
        
        # Load model from registry
        if version:
            model_uri = f"models:/{model_name}/{version}"
        elif stage:
            model_uri = f"models:/{model_name}/{stage}"
        else:
            model_uri = f"models:/{model_name}/latest"
        
        logger.info(f"Loading model from registry: {model_uri}")
        model = mlflow.pyfunc.load_model(model_uri)
        
        # Cache the model
        model_cache[cache_key] = {
            'model': model,
            'model_name': model_name,
            'version': version or stage,
            'loaded_at': datetime.now().isoformat()
        }
        
        return model_cache[cache_key]
        
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise HTTPException(status_code=404, detail=f"Model not found: {str(e)}")

@app.post("/predict/{model_name}", response_model=PredictionResponse)
async def predict(model_name: str, request: PredictionRequest, 
                 version: Optional[str] = None, stage: Optional[str] = "Production"):
    """Make predictions using a specific model"""
    try:
        # Load model
        model_info = load_model_from_registry(model_name, version, stage)
        model = model_info['model']
        
        # Prepare input data
        if request.features:
            df = pd.DataFrame(request.data, columns=request.features)
        else:
            df = pd.DataFrame(request.data)
        
        # Make predictions
        predictions = model.predict(df)
        
        # Convert predictions to list if numpy array
        if isinstance(predictions, np.ndarray):
            predictions = predictions.tolist()
        elif not isinstance(predictions, list):
            predictions = [predictions]
        
        return PredictionResponse(
            predictions=predictions,
            model_name=model_name,
            model_version=model_info['version'],
            prediction_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error making predictions: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/{model_name}/batch", response_model=PredictionResponse)
async def predict_batch(model_name: str, request: PredictionRequest,
                       background_tasks: BackgroundTasks,
                       version: Optional[str] = None, 
                       stage: Optional[str] = "Production"):
    """Make batch predictions (same as regular predict but can be extended for async processing)"""
    return await predict(model_name, request, version, stage)

@app.get("/models/{model_name}/metadata")
async def get_model_metadata(model_name: str, version: Optional[str] = None, 
                           stage: Optional[str] = "Production"):
    """Get model metadata and performance metrics"""
    try:
        # Get model version info
        if version:
            model_version = client.get_model_version(model_name, version)
        else:
            versions = client.get_latest_versions(model_name, [stage])
            if not versions:
                raise HTTPException(status_code=404, detail=f"No model found in {stage} stage")
            model_version = versions[0]
        
        # Get run info and metrics
        run = client.get_run(model_version.run_id)
        
        metadata = {
            'model_name': model_name,
            'version': model_version.version,
            'stage': model_version.current_stage,
            'status': model_version.status,
            'description': model_version.description,
            'tags': dict(model_version.tags) if model_version.tags else {},
            'creation_timestamp': model_version.creation_timestamp,
            'last_updated_timestamp': model_version.last_updated_timestamp,
            'run_id': model_version.run_id,
            'metrics': run.data.metrics,
            'params': run.data.params
        }
        
        return metadata
        
    except Exception as e:
        logger.error(f"Error getting model metadata: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/models/{model_name}/promote")
async def promote_model(model_name: str, version: str, target_stage: str):
    """Promote a model version to a different stage"""
    try:
        valid_stages = ["Staging", "Production", "Archived"]
        if target_stage not in valid_stages:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid stage. Must be one of: {valid_stages}"
            )
        
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage=target_stage,
            archive_existing_versions=True
        )
        
        # Clear cache for this model
        cache_keys_to_remove = [key for key in model_cache.keys() if key.startswith(model_name)]
        for key in cache_keys_to_remove:
            del model_cache[key]
        
        return {
            "message": f"Model {model_name} version {version} promoted to {target_stage}",
            "model_name": model_name,
            "version": version,
            "new_stage": target_stage
        }
        
    except Exception as e:
        logger.error(f"Error promoting model: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/cache")
async def clear_model_cache():
    """Clear the model cache"""
    global model_cache
    cache_size = len(model_cache)
    model_cache.clear()
    
    return {
        "message": f"Model cache cleared. Removed {cache_size} cached models.",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/cache/info")
async def get_cache_info():
    """Get information about cached models"""
    cache_info = []
    
    for key, value in model_cache.items():
        info = {
            'cache_key': key,
            'model_name': value['model_name'],
            'version': value['version'],
            'loaded_at': value['loaded_at']
        }
        cache_info.append(info)
    
    return {
        'cached_models': cache_info,
        'total_cached': len(model_cache),
        'timestamp': datetime.now().isoformat()
    }

# Example prediction endpoint for testing
@app.post("/test/predict")
async def test_predict():
    """Test prediction endpoint with dummy data"""
    try:
        # Create dummy data
        dummy_data = [[1.0, 2.0, 3.0, 4.0, 5.0]]
        
        # Try to find any production model
        models = client.list_registered_models()
        if not models:
            return {"message": "No models available for testing"}
        
        # Use the first available model
        model_name = models[0].name
        
        request = PredictionRequest(data=dummy_data)
        return await predict(model_name, request)
        
    except Exception as e:
        return {"error": str(e), "message": "Test prediction failed"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
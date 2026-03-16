"""
Deployment Management API
FastAPI service for managing model deployments
"""

import logging
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
import uvicorn

from deployment_manager import DeploymentManager, DeploymentConfig, DeploymentStatus
from model_loader import get_model_loader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Model Deployment API",
    description="API for managing ML model deployments",
    version="1.0.0"
)

# Global deployment manager
deployment_manager = DeploymentManager()

class DeployRequest(BaseModel):
    model_name: str
    model_version: str
    model_stage: str = "Production"
    replicas: int = 2
    cpu_request: str = "100m"
    cpu_limit: str = "500m"
    memory_request: str = "256Mi"
    memory_limit: str = "512Mi"

class RollingUpdateRequest(BaseModel):
    model_name: str
    new_version: str
    config: Optional[DeployRequest] = None

@app.get("/")
async def root():
    return {
        "service": "Model Deployment API",
        "version": "1.0.0",
        "status": "healthy"
    }

@app.post("/deploy")
async def deploy_model(request: DeployRequest, background_tasks: BackgroundTasks):
    """Deploy a new model"""
    try:
        config = DeploymentConfig(
            model_name=request.model_name,
            model_version=request.model_version,
            model_stage=request.model_stage,
            replicas=request.replicas,
            cpu_request=request.cpu_request,
            cpu_limit=request.cpu_limit,
            memory_request=request.memory_request,
            memory_limit=request.memory_limit
        )
        
        deployment_name = deployment_manager.deploy_model(config)
        
        return {
            "message": "Model deployment started",
            "deployment_name": deployment_name,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/rolling-update")
async def rolling_update(request: RollingUpdateRequest):
    """Perform rolling update"""
    try:
        config = None
        if request.config:
            config = DeploymentConfig(
                model_name=request.config.model_name,
                model_version=request.config.model_version,
                model_stage=request.config.model_stage,
                replicas=request.config.replicas,
                cpu_request=request.config.cpu_request,
                cpu_limit=request.config.cpu_limit,
                memory_request=request.config.memory_request,
                memory_limit=request.config.memory_limit
            )
        
        deployment_name = deployment_manager.rolling_update(
            request.model_name, request.new_version, config
        )
        
        return {
            "message": "Rolling update completed",
            "deployment_name": deployment_name,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@app.get("/deployments", response_model=List[DeploymentStatus])
async def list_deployments():
    """List all deployments"""
    try:
        deployments = deployment_manager.list_deployments()
        return deployments
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/deployments/{deployment_name}")
async def get_deployment_status(deployment_name: str):
    """Get deployment status"""
    try:
        status = deployment_manager.get_deployment_status(deployment_name)
        if not status:
            raise HTTPException(status_code=404, detail="Deployment not found")
        return status
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/deployments/{deployment_name}")
async def delete_deployment(deployment_name: str):
    """Delete a deployment"""
    try:
        success = deployment_manager.delete_deployment(deployment_name)
        if success:
            return {
                "message": f"Deployment {deployment_name} deleted successfully",
                "timestamp": datetime.now().isoformat()
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to delete deployment")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models")
async def list_models():
    """List available models from MLflow"""
    try:
        model_loader = get_model_loader()
        models = model_loader.list_models()
        return {"models": models, "timestamp": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/models/{model_name}/versions")
async def get_model_versions(model_name: str):
    """Get model versions"""
    try:
        model_loader = get_model_loader()
        versions = model_loader.get_model_versions(model_name)
        return {
            "model_name": model_name,
            "versions": versions,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
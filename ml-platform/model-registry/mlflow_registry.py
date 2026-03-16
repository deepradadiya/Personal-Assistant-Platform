"""
MLflow Model Registry Management
Handles model registration, versioning, and lifecycle management
"""

import mlflow
import mlflow.sklearn
import mlflow.pytorch
import mlflow.xgboost
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime
import json
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLflowModelRegistry:
    """MLflow Model Registry management class"""
    
    def __init__(self, tracking_uri: str = "http://mlflow:5000"):
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
    
    def register_model(self, model, model_name: str, run_id: str = None,
                      artifact_path: str = "model", tags: Dict[str, str] = None,
                      description: str = None) -> str:
        """Register a model in MLflow Model Registry"""
        logger.info(f"Registering model: {model_name}")
        
        try:
            # If no run_id provided, create a new run
            if run_id is None:
                with mlflow.start_run() as run:
                    # Log the model based on its type
                    if hasattr(model, 'fit') and hasattr(model, 'predict'):
                        # Scikit-learn model
                        mlflow.sklearn.log_model(model, artifact_path)
                    elif hasattr(model, 'state_dict'):
                        # PyTorch model
                        mlflow.pytorch.log_model(model, artifact_path)
                    else:
                        # Generic model
                        mlflow.sklearn.log_model(model, artifact_path)
                    
                    run_id = run.info.run_id
            
            # Register the model
            model_uri = f"runs:/{run_id}/{artifact_path}"
            result = mlflow.register_model(model_uri, model_name)
            
            # Add tags and description if provided
            if tags:
                for key, value in tags.items():
                    self.client.set_model_version_tag(
                        model_name, result.version, key, value
                    )
            
            if description:
                self.client.update_model_version(
                    model_name, result.version, description=description
                )
            
            logger.info(f"Model registered successfully. Version: {result.version}")
            return result.version
            
        except Exception as e:
            logger.error(f"Error registering model: {str(e)}")
            raise
    
    def create_registered_model(self, name: str, tags: Dict[str, str] = None,
                              description: str = None) -> None:
        """Create a new registered model"""
        try:
            self.client.create_registered_model(name, tags, description)
            logger.info(f"Created registered model: {name}")
        except Exception as e:
            if "already exists" in str(e):
                logger.info(f"Registered model {name} already exists")
            else:
                logger.error(f"Error creating registered model: {str(e)}")
                raise
    
    def transition_model_stage(self, model_name: str, version: str, 
                             stage: str, archive_existing: bool = True) -> None:
        """Transition model to a specific stage"""
        valid_stages = ["Staging", "Production", "Archived"]
        
        if stage not in valid_stages:
            raise ValueError(f"Invalid stage. Must be one of: {valid_stages}")
        
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing
            )
            logger.info(f"Model {model_name} version {version} transitioned to {stage}")
        except Exception as e:
            logger.error(f"Error transitioning model stage: {str(e)}")
            raise
    
    def get_model_versions(self, model_name: str, stages: List[str] = None) -> List[Dict]:
        """Get model versions for a registered model"""
        try:
            versions = self.client.get_latest_versions(model_name, stages)
            
            version_info = []
            for version in versions:
                info = {
                    'version': version.version,
                    'stage': version.current_stage,
                    'status': version.status,
                    'creation_timestamp': version.creation_timestamp,
                    'last_updated_timestamp': version.last_updated_timestamp,
                    'run_id': version.run_id,
                    'source': version.source,
                    'description': version.description,
                    'tags': dict(version.tags) if version.tags else {}
                }
                version_info.append(info)
            
            return version_info
            
        except Exception as e:
            logger.error(f"Error getting model versions: {str(e)}")
            raise
    
    def load_model(self, model_name: str, version: str = None, 
                  stage: str = None) -> Any:
        """Load a model from the registry"""
        try:
            if version:
                model_uri = f"models:/{model_name}/{version}"
            elif stage:
                model_uri = f"models:/{model_name}/{stage}"
            else:
                # Load latest version
                model_uri = f"models:/{model_name}/latest"
            
            model = mlflow.pyfunc.load_model(model_uri)
            logger.info(f"Loaded model: {model_name}")
            return model
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def delete_model_version(self, model_name: str, version: str) -> None:
        """Delete a specific model version"""
        try:
            self.client.delete_model_version(model_name, version)
            logger.info(f"Deleted model version: {model_name} v{version}")
        except Exception as e:
            logger.error(f"Error deleting model version: {str(e)}")
            raise
    
    def delete_registered_model(self, model_name: str) -> None:
        """Delete a registered model"""
        try:
            self.client.delete_registered_model(model_name)
            logger.info(f"Deleted registered model: {model_name}")
        except Exception as e:
            logger.error(f"Error deleting registered model: {str(e)}")
            raise
    
    def list_registered_models(self) -> List[Dict]:
        """List all registered models"""
        try:
            models = self.client.list_registered_models()
            
            model_info = []
            for model in models:
                info = {
                    'name': model.name,
                    'creation_timestamp': model.creation_timestamp,
                    'last_updated_timestamp': model.last_updated_timestamp,
                    'description': model.description,
                    'tags': dict(model.tags) if model.tags else {},
                    'latest_versions': [
                        {
                            'version': v.version,
                            'stage': v.current_stage,
                            'status': v.status
                        } for v in model.latest_versions
                    ]
                }
                model_info.append(info)
            
            return model_info
            
        except Exception as e:
            logger.error(f"Error listing registered models: {str(e)}")
            raise
    
    def search_model_versions(self, filter_string: str = None) -> List[Dict]:
        """Search model versions with filter"""
        try:
            versions = self.client.search_model_versions(filter_string)
            
            version_info = []
            for version in versions:
                info = {
                    'name': version.name,
                    'version': version.version,
                    'stage': version.current_stage,
                    'status': version.status,
                    'creation_timestamp': version.creation_timestamp,
                    'run_id': version.run_id,
                    'tags': dict(version.tags) if version.tags else {}
                }
                version_info.append(info)
            
            return version_info
            
        except Exception as e:
            logger.error(f"Error searching model versions: {str(e)}")
            raise
    
    def get_model_performance_metrics(self, model_name: str, version: str) -> Dict[str, Any]:
        """Get performance metrics for a model version"""
        try:
            # Get the run associated with the model version
            model_version = self.client.get_model_version(model_name, version)
            run_id = model_version.run_id
            
            # Get metrics from the run
            run = self.client.get_run(run_id)
            metrics = run.data.metrics
            params = run.data.params
            
            return {
                'metrics': metrics,
                'params': params,
                'run_id': run_id,
                'model_name': model_name,
                'version': version
            }
            
        except Exception as e:
            logger.error(f"Error getting model performance metrics: {str(e)}")
            raise
    
    def compare_model_versions(self, model_name: str, versions: List[str]) -> pd.DataFrame:
        """Compare performance metrics across model versions"""
        try:
            comparison_data = []
            
            for version in versions:
                perf_data = self.get_model_performance_metrics(model_name, version)
                
                row_data = {
                    'version': version,
                    'model_name': model_name
                }
                
                # Add metrics
                for metric, value in perf_data['metrics'].items():
                    row_data[f'metric_{metric}'] = value
                
                # Add key parameters
                for param, value in perf_data['params'].items():
                    row_data[f'param_{param}'] = value
                
                comparison_data.append(row_data)
            
            return pd.DataFrame(comparison_data)
            
        except Exception as e:
            logger.error(f"Error comparing model versions: {str(e)}")
            raise
    
    def promote_best_model(self, model_name: str, metric_name: str = "accuracy",
                          higher_is_better: bool = True) -> str:
        """Promote the best performing model to production"""
        try:
            # Get all staging models
            staging_versions = self.get_model_versions(model_name, ["Staging"])
            
            if not staging_versions:
                raise ValueError(f"No staging versions found for model {model_name}")
            
            best_version = None
            best_metric_value = float('-inf') if higher_is_better else float('inf')
            
            # Find the best performing version
            for version_info in staging_versions:
                version = version_info['version']
                perf_data = self.get_model_performance_metrics(model_name, version)
                
                metric_key = f"test_{metric_name}"
                if metric_key in perf_data['metrics']:
                    metric_value = perf_data['metrics'][metric_key]
                    
                    if higher_is_better:
                        if metric_value > best_metric_value:
                            best_metric_value = metric_value
                            best_version = version
                    else:
                        if metric_value < best_metric_value:
                            best_metric_value = metric_value
                            best_version = version
            
            if best_version:
                # Promote to production
                self.transition_model_stage(model_name, best_version, "Production")
                
                # Add promotion tag
                self.client.set_model_version_tag(
                    model_name, best_version, "promoted_metric", metric_name
                )
                self.client.set_model_version_tag(
                    model_name, best_version, "promoted_value", str(best_metric_value)
                )
                self.client.set_model_version_tag(
                    model_name, best_version, "promotion_date", datetime.now().isoformat()
                )
                
                logger.info(f"Promoted model {model_name} version {best_version} to production")
                logger.info(f"Best {metric_name}: {best_metric_value}")
                
                return best_version
            else:
                raise ValueError(f"No valid metric {metric_name} found for comparison")
                
        except Exception as e:
            logger.error(f"Error promoting best model: {str(e)}")
            raise
    
    def create_model_alias(self, model_name: str, version: str, alias: str) -> None:
        """Create an alias for a model version"""
        try:
            self.client.set_registered_model_alias(model_name, alias, version)
            logger.info(f"Created alias '{alias}' for model {model_name} version {version}")
        except Exception as e:
            logger.error(f"Error creating model alias: {str(e)}")
            raise
    
    def get_model_by_alias(self, model_name: str, alias: str) -> Any:
        """Load model by alias"""
        try:
            model_uri = f"models:/{model_name}@{alias}"
            model = mlflow.pyfunc.load_model(model_uri)
            logger.info(f"Loaded model: {model_name}@{alias}")
            return model
        except Exception as e:
            logger.error(f"Error loading model by alias: {str(e)}")
            raise
    
    def export_model_registry_info(self, output_path: str = "/tmp/model_registry_info.json") -> None:
        """Export model registry information to JSON"""
        try:
            registry_info = {
                'registered_models': self.list_registered_models(),
                'export_timestamp': datetime.now().isoformat()
            }
            
            with open(output_path, 'w') as f:
                json.dump(registry_info, f, indent=2, default=str)
            
            logger.info(f"Model registry info exported to {output_path}")
            
        except Exception as e:
            logger.error(f"Error exporting model registry info: {str(e)}")
            raise

def main():
    """Example usage of MLflow Model Registry"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    
    # Initialize registry
    registry = MLflowModelRegistry()
    
    # Create sample data and model
    np.random.seed(42)
    X = np.random.randn(1000, 10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Create registered model
    model_name = "example_classifier"
    registry.create_registered_model(
        model_name,
        description="Example classifier for demonstration"
    )
    
    # Register model version
    version = registry.register_model(
        model,
        model_name,
        tags={"environment": "development", "algorithm": "random_forest"},
        description="Initial model version"
    )
    
    # Transition to staging
    registry.transition_model_stage(model_name, version, "Staging")
    
    # List registered models
    models = registry.list_registered_models()
    print("Registered models:", models)
    
    # Export registry info
    registry.export_model_registry_info()
    
    print("Model registry operations completed successfully!")

if __name__ == "__main__":
    main()
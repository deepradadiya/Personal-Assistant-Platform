import mlflow
import mlflow.tracking
from mlflow.tracking import MlflowClient
import os
import sys

def setup_mlflow():
    """Setup MLflow tracking server"""
    
    # Set backend store URI (PostgreSQL)
    backend_store_uri = os.getenv(
        "MLFLOW_BACKEND_STORE_URI", 
        "postgresql://admin:password@localhost:5432/ai_platform"
    )
    
    # Set artifact store (local filesystem for now, could be S3)
    artifact_store = os.getenv("MLFLOW_ARTIFACT_STORE", "/tmp/mlflow-artifacts")
    
    # Ensure artifact directory exists
    os.makedirs(artifact_store, exist_ok=True)
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri(backend_store_uri)
    
    print(f"MLflow backend store: {backend_store_uri}")
    print(f"MLflow artifact store: {artifact_store}")
    
    return backend_store_uri, artifact_store

def create_experiments():
    """Create default experiments"""
    
    client = MlflowClient()
    
    experiments = [
        "recommendation-models",
        "multimodal-models", 
        "search-models",
        "llm-models"
    ]
    
    for exp_name in experiments:
        try:
            experiment = client.get_experiment_by_name(exp_name)
            if experiment is None:
                experiment_id = client.create_experiment(exp_name)
                print(f"Created experiment: {exp_name} (ID: {experiment_id})")
            else:
                print(f"Experiment already exists: {exp_name}")
        except Exception as e:
            print(f"Error creating experiment {exp_name}: {e}")

if __name__ == "__main__":
    # Setup MLflow
    backend_uri, artifact_store = setup_mlflow()
    
    # Create experiments
    create_experiments()
    
    # Start MLflow server
    import subprocess
    
    cmd = [
        "mlflow", "server",
        "--backend-store-uri", backend_uri,
        "--default-artifact-root", artifact_store,
        "--host", "0.0.0.0",
        "--port", "5000"
    ]
    
    print("Starting MLflow server...")
    print(f"Command: {' '.join(cmd)}")
    
    subprocess.run(cmd)
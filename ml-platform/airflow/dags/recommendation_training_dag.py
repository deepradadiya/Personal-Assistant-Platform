"""
Recommendation System Training DAG
Specialized pipeline for training recommendation models
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
import mlflow
import mlflow.pytorch
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email_on_failure': True,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'recommendation_training_pipeline',
    default_args=default_args,
    description='Recommendation system training pipeline',
    schedule_interval='@weekly',
    catchup=False,
    tags=['recommendation', 'deep-learning', 'mlflow'],
)

class RecommendationNet(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim=50):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)
        self.fc = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, user_ids, item_ids):
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        x = torch.cat([user_emb, item_emb], dim=1)
        return self.fc(x)

def setup_mlflow():
    """Setup MLflow tracking"""
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("recommendation_training")

def generate_recommendation_data(**context):
    """Generate synthetic recommendation data"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="data_generation") as run:
        print("Generating recommendation data...")
        
        # Parameters
        n_users = 1000
        n_items = 500
        n_interactions = 50000
        
        # Generate user-item interactions
        np.random.seed(42)
        user_ids = np.random.randint(0, n_users, n_interactions)
        item_ids = np.random.randint(0, n_items, n_interactions)
        
        # Generate ratings (implicit feedback)
        ratings = np.random.choice([0, 1], n_interactions, p=[0.3, 0.7])
        
        # Create DataFrame
        df = pd.DataFrame({
            'user_id': user_ids,
            'item_id': item_ids,
            'rating': ratings
        })
        
        # Remove duplicates and keep last interaction
        df = df.drop_duplicates(subset=['user_id', 'item_id'], keep='last')
        
        # Save data
        data_path = '/tmp/recommendation_data.csv'
        df.to_csv(data_path, index=False)
        
        # Log parameters
        mlflow.log_param("n_users", n_users)
        mlflow.log_param("n_items", n_items)
        mlflow.log_param("n_interactions", len(df))
        mlflow.log_artifact(data_path, "raw_data")
        
        print(f"Generated {len(df)} unique interactions")
        return data_path

def prepare_features(**context):
    """Prepare features for recommendation model"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="feature_preparation") as run:
        print("Preparing features...")
        
        # Load data
        data_path = context['task_instance'].xcom_pull(task_ids='generate_data')
        df = pd.read_csv(data_path)
        
        # Add user and item features
        user_stats = df.groupby('user_id').agg({
            'rating': ['count', 'mean'],
            'item_id': 'nunique'
        }).round(4)
        user_stats.columns = ['user_interaction_count', 'user_avg_rating', 'user_unique_items']
        
        item_stats = df.groupby('item_id').agg({
            'rating': ['count', 'mean'],
            'user_id': 'nunique'
        }).round(4)
        item_stats.columns = ['item_interaction_count', 'item_avg_rating', 'item_unique_users']
        
        # Merge features
        df = df.merge(user_stats, left_on='user_id', right_index=True, how='left')
        df = df.merge(item_stats, left_on='item_id', right_index=True, how='left')
        
        # Save processed data
        processed_path = '/tmp/processed_recommendation_data.csv'
        df.to_csv(processed_path, index=False)
        
        # Log feature info
        mlflow.log_param("total_features", len(df.columns) - 1)
        mlflow.log_artifact(processed_path, "processed_data")
        
        print(f"Feature preparation completed. Shape: {df.shape}")
        return processed_path

def train_recommendation_model(**context):
    """Train deep learning recommendation model"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_training") as run:
        print("Training recommendation model...")
        
        # Load data
        data_path = context['task_instance'].xcom_pull(task_ids='prepare_features')
        df = pd.read_csv(data_path)
        
        # Prepare data for PyTorch
        n_users = df['user_id'].nunique()
        n_items = df['item_id'].nunique()
        
        # Split data
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
        
        # Convert to tensors
        train_users = torch.LongTensor(train_df['user_id'].values)
        train_items = torch.LongTensor(train_df['item_id'].values)
        train_ratings = torch.FloatTensor(train_df['rating'].values)
        
        test_users = torch.LongTensor(test_df['user_id'].values)
        test_items = torch.LongTensor(test_df['item_id'].values)
        test_ratings = torch.FloatTensor(test_df['rating'].values)
        
        # Initialize model
        embedding_dim = 64
        model = RecommendationNet(n_users, n_items, embedding_dim)
        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        # Training parameters
        epochs = 50
        batch_size = 1024
        
        # Log hyperparameters
        mlflow.log_param("embedding_dim", embedding_dim)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", 0.001)
        mlflow.log_param("n_users", n_users)
        mlflow.log_param("n_items", n_items)
        
        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            n_batches = len(train_users) // batch_size
            
            for i in range(0, len(train_users), batch_size):
                batch_users = train_users[i:i+batch_size]
                batch_items = train_items[i:i+batch_size]
                batch_ratings = train_ratings[i:i+batch_size]
                
                optimizer.zero_grad()
                predictions = model(batch_users, batch_items).squeeze()
                loss = criterion(predictions, batch_ratings)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            avg_loss = total_loss / n_batches
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        # Save model
        model_path = '/tmp/recommendation_model.pth'
        torch.save(model.state_dict(), model_path)
        
        # Save test data
        test_data_path = '/tmp/test_recommendation_data.csv'
        test_df.to_csv(test_data_path, index=False)
        
        print("Model training completed")
        return {
            'model_path': model_path,
            'test_data_path': test_data_path,
            'n_users': n_users,
            'n_items': n_items,
            'embedding_dim': embedding_dim
        }

def evaluate_recommendation_model(**context):
    """Evaluate recommendation model"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_evaluation") as run:
        print("Evaluating recommendation model...")
        
        # Get training results
        train_results = context['task_instance'].xcom_pull(task_ids='train_model')
        model_path = train_results['model_path']
        test_data_path = train_results['test_data_path']
        n_users = train_results['n_users']
        n_items = train_results['n_items']
        embedding_dim = train_results['embedding_dim']
        
        # Load model
        model = RecommendationNet(n_users, n_items, embedding_dim)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # Load test data
        test_df = pd.read_csv(test_data_path)
        test_users = torch.LongTensor(test_df['user_id'].values)
        test_items = torch.LongTensor(test_df['item_id'].values)
        test_ratings = torch.FloatTensor(test_df['rating'].values)
        
        # Make predictions
        with torch.no_grad():
            predictions = model(test_users, test_items).squeeze()
            
        # Calculate metrics
        mse = torch.mean((predictions - test_ratings) ** 2).item()
        mae = torch.mean(torch.abs(predictions - test_ratings)).item()
        
        # Binary classification metrics
        binary_preds = (predictions > 0.5).float()
        accuracy = (binary_preds == test_ratings).float().mean().item()
        
        # Log metrics
        mlflow.log_metric("test_mse", mse)
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_accuracy", accuracy)
        
        print(f"Evaluation completed. MSE: {mse:.4f}, Accuracy: {accuracy:.4f}")
        
        return {
            'model_path': model_path,
            'mse': mse,
            'accuracy': accuracy,
            'model_quality': "good" if accuracy > 0.7 else "poor"
        }

def register_recommendation_model(**context):
    """Register recommendation model"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_registration") as run:
        print("Registering recommendation model...")
        
        # Get evaluation results
        eval_results = context['task_instance'].xcom_pull(task_ids='evaluate_model')
        model_path = eval_results['model_path']
        accuracy = eval_results['accuracy']
        model_quality = eval_results['model_quality']
        
        if model_quality == "good":
            # Log PyTorch model
            train_results = context['task_instance'].xcom_pull(task_ids='train_model')
            n_users = train_results['n_users']
            n_items = train_results['n_items']
            embedding_dim = train_results['embedding_dim']
            
            model = RecommendationNet(n_users, n_items, embedding_dim)
            model.load_state_dict(torch.load(model_path))
            
            # Register model
            model_name = "recommendation_neural_network"
            
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                registered_model_name=model_name
            )
            
            # Add version tags
            client = mlflow.tracking.MlflowClient()
            latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
            
            client.set_model_version_tag(
                name=model_name,
                version=latest_version.version,
                key="accuracy",
                value=str(accuracy)
            )
            
            print(f"Model registered successfully. Version: {latest_version.version}")
            return f"Model registered as version {latest_version.version}"
        else:
            print("Model quality insufficient for registration")
            return "Model not registered due to poor quality"

# Define tasks
generate_data_task = PythonOperator(
    task_id='generate_data',
    python_callable=generate_recommendation_data,
    dag=dag,
)

prepare_features_task = PythonOperator(
    task_id='prepare_features',
    python_callable=prepare_features,
    dag=dag,
)

train_model_task = PythonOperator(
    task_id='train_model',
    python_callable=train_recommendation_model,
    dag=dag,
)

evaluate_model_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_recommendation_model,
    dag=dag,
)

register_model_task = PythonOperator(
    task_id='register_model',
    python_callable=register_recommendation_model,
    dag=dag,
)

# Set dependencies
generate_data_task >> prepare_features_task >> train_model_task >> evaluate_model_task >> register_model_task
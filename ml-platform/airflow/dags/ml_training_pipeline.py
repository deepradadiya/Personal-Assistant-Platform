"""
ML Training Pipeline DAG
Orchestrates the complete ML training workflow with MLflow integration
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
import mlflow
import mlflow.sklearn
import mlflow.pytorch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
import os

# Default arguments for the DAG
default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'ml_training_pipeline',
    default_args=default_args,
    description='Complete ML training pipeline with MLflow',
    schedule_interval='@daily',
    catchup=False,
    tags=['ml', 'training', 'mlflow'],
)

def setup_mlflow():
    """Setup MLflow tracking"""
    mlflow.set_tracking_uri("http://mlflow:5000")
    mlflow.set_experiment("ml_training_pipeline")

def data_ingestion(**context):
    """Data ingestion stage"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="data_ingestion") as run:
        # Simulate data ingestion
        print("Starting data ingestion...")
        
        # Generate sample data (replace with actual data source)
        np.random.seed(42)
        n_samples = 10000
        n_features = 20
        
        X = np.random.randn(n_samples, n_features)
        y = (X[:, 0] + X[:, 1] + np.random.randn(n_samples) * 0.1 > 0).astype(int)
        
        # Create DataFrame
        feature_names = [f'feature_{i}' for i in range(n_features)]
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        # Save raw data
        data_path = '/tmp/raw_data.csv'
        df.to_csv(data_path, index=False)
        
        # Log data info to MLflow
        mlflow.log_param("n_samples", n_samples)
        mlflow.log_param("n_features", n_features)
        mlflow.log_param("data_path", data_path)
        mlflow.log_artifact(data_path, "raw_data")
        
        print(f"Data ingestion completed. Shape: {df.shape}")
        return data_path

def feature_engineering(**context):
    """Feature engineering stage"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="feature_engineering") as run:
        print("Starting feature engineering...")
        
        # Load raw data
        data_path = context['task_instance'].xcom_pull(task_ids='data_ingestion')
        df = pd.read_csv(data_path)
        
        # Feature engineering
        # Add polynomial features
        df['feature_0_squared'] = df['feature_0'] ** 2
        df['feature_1_squared'] = df['feature_1'] ** 2
        df['feature_0_1_interaction'] = df['feature_0'] * df['feature_1']
        
        # Add statistical features
        feature_cols = [col for col in df.columns if col.startswith('feature_') and not col.endswith('_squared')]
        df['feature_mean'] = df[feature_cols].mean(axis=1)
        df['feature_std'] = df[feature_cols].std(axis=1)
        
        # Save processed data
        processed_path = '/tmp/processed_data.csv'
        df.to_csv(processed_path, index=False)
        
        # Log feature engineering info
        mlflow.log_param("new_features_count", 5)
        mlflow.log_param("total_features", len(df.columns) - 1)  # -1 for target
        mlflow.log_artifact(processed_path, "processed_data")
        
        print(f"Feature engineering completed. New shape: {df.shape}")
        return processed_path

def model_training(**context):
    """Model training stage"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_training") as run:
        print("Starting model training...")
        
        # Load processed data
        data_path = context['task_instance'].xcom_pull(task_ids='feature_engineering')
        df = pd.read_csv(data_path)
        
        # Prepare features and target
        X = df.drop('target', axis=1)
        y = df['target']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Save model
        model_path = '/tmp/model.joblib'
        joblib.dump(model, model_path)
        
        # Log model parameters
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 10)
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        
        # Store test data for evaluation
        test_data_path = '/tmp/test_data.csv'
        test_df = pd.concat([X_test, y_test], axis=1)
        test_df.to_csv(test_data_path, index=False)
        
        print("Model training completed")
        return {'model_path': model_path, 'test_data_path': test_data_path}

def model_evaluation(**context):
    """Model evaluation stage"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_evaluation") as run:
        print("Starting model evaluation...")
        
        # Get paths from previous task
        paths = context['task_instance'].xcom_pull(task_ids='model_training')
        model_path = paths['model_path']
        test_data_path = paths['test_data_path']
        
        # Load model and test data
        model = joblib.load(model_path)
        test_df = pd.read_csv(test_data_path)
        
        X_test = test_df.drop('target', axis=1)
        y_test = test_df['target']
        
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Feature importance
        feature_importance = dict(zip(X_test.columns, model.feature_importances_))
        for feature, importance in feature_importance.items():
            mlflow.log_metric(f"feature_importance_{feature}", importance)
        
        print(f"Model evaluation completed. Accuracy: {accuracy:.4f}")
        
        # Determine if model should be registered
        model_quality = "good" if accuracy > 0.8 else "poor"
        return {
            'model_path': model_path,
            'accuracy': accuracy,
            'model_quality': model_quality,
            'metrics': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
        }

def model_registration(**context):
    """Model registration stage"""
    setup_mlflow()
    
    with mlflow.start_run(run_name="model_registration") as run:
        print("Starting model registration...")
        
        # Get evaluation results
        eval_results = context['task_instance'].xcom_pull(task_ids='model_evaluation')
        model_path = eval_results['model_path']
        accuracy = eval_results['accuracy']
        model_quality = eval_results['model_quality']
        
        # Only register good models
        if model_quality == "good":
            # Load and log model
            model = joblib.load(model_path)
            
            # Register model with MLflow
            model_name = "recommendation_classifier"
            
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                registered_model_name=model_name
            )
            
            # Add model version tags
            client = mlflow.tracking.MlflowClient()
            latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
            
            client.set_model_version_tag(
                name=model_name,
                version=latest_version.version,
                key="accuracy",
                value=str(accuracy)
            )
            
            client.set_model_version_tag(
                name=model_name,
                version=latest_version.version,
                key="stage",
                value="staging"
            )
            
            print(f"Model registered successfully. Version: {latest_version.version}")
            return f"Model registered as version {latest_version.version}"
        else:
            print("Model quality insufficient for registration")
            return "Model not registered due to poor quality"

# Define tasks
data_ingestion_task = PythonOperator(
    task_id='data_ingestion',
    python_callable=data_ingestion,
    dag=dag,
)

feature_engineering_task = PythonOperator(
    task_id='feature_engineering',
    python_callable=feature_engineering,
    dag=dag,
)

model_training_task = PythonOperator(
    task_id='model_training',
    python_callable=model_training,
    dag=dag,
)

model_evaluation_task = PythonOperator(
    task_id='model_evaluation',
    python_callable=model_evaluation,
    dag=dag,
)

model_registration_task = PythonOperator(
    task_id='model_registration',
    python_callable=model_registration,
    dag=dag,
)

# Set task dependencies
data_ingestion_task >> feature_engineering_task >> model_training_task >> model_evaluation_task >> model_registration_task
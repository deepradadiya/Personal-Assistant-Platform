"""
Data Ingestion Module
Handles data loading from various sources with MLflow logging
"""

import pandas as pd
import numpy as np
import mlflow
import mlflow.data
from typing import Dict, Any, Optional
import os
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestionPipeline:
    """Data ingestion pipeline with MLflow integration"""
    
    def __init__(self, mlflow_tracking_uri: str = "http://mlflow:5000"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    
    def ingest_csv_data(self, file_path: str, experiment_name: str = "data_ingestion") -> pd.DataFrame:
        """Ingest data from CSV file"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"csv_ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info(f"Starting CSV data ingestion from {file_path}")
            
            # Load data
            df = pd.read_csv(file_path)
            
            # Log data characteristics
            self._log_data_info(df, file_path)
            
            # Log artifact
            mlflow.log_artifact(file_path, "raw_data")
            
            logger.info(f"CSV ingestion completed. Shape: {df.shape}")
            return df
    
    def ingest_database_data(self, connection_string: str, query: str, 
                           experiment_name: str = "data_ingestion") -> pd.DataFrame:
        """Ingest data from database"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"db_ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Starting database data ingestion")
            
            # In a real scenario, you would use actual database connection
            # For demo purposes, we'll simulate database data
            df = self._simulate_database_data()
            
            # Log data characteristics
            self._log_data_info(df, "database")
            mlflow.log_param("connection_string", connection_string)
            mlflow.log_param("query", query)
            
            logger.info(f"Database ingestion completed. Shape: {df.shape}")
            return df
    
    def ingest_api_data(self, api_endpoint: str, params: Dict[str, Any] = None,
                       experiment_name: str = "data_ingestion") -> pd.DataFrame:
        """Ingest data from API endpoint"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"api_ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info(f"Starting API data ingestion from {api_endpoint}")
            
            # In a real scenario, you would make actual API calls
            # For demo purposes, we'll simulate API data
            df = self._simulate_api_data()
            
            # Log data characteristics
            self._log_data_info(df, api_endpoint)
            mlflow.log_param("api_endpoint", api_endpoint)
            mlflow.log_param("api_params", str(params))
            
            logger.info(f"API ingestion completed. Shape: {df.shape}")
            return df
    
    def ingest_streaming_data(self, stream_config: Dict[str, Any],
                            experiment_name: str = "data_ingestion") -> pd.DataFrame:
        """Ingest streaming data (batch simulation)"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"stream_ingestion_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Starting streaming data ingestion")
            
            # Simulate streaming data batch
            df = self._simulate_streaming_data()
            
            # Log data characteristics
            self._log_data_info(df, "streaming")
            mlflow.log_param("stream_config", str(stream_config))
            
            logger.info(f"Streaming ingestion completed. Shape: {df.shape}")
            return df
    
    def _log_data_info(self, df: pd.DataFrame, source: str):
        """Log data information to MLflow"""
        # Basic statistics
        mlflow.log_param("data_source", source)
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("n_columns", len(df.columns))
        mlflow.log_param("memory_usage_mb", df.memory_usage(deep=True).sum() / 1024 / 1024)
        
        # Data types
        dtype_counts = df.dtypes.value_counts().to_dict()
        for dtype, count in dtype_counts.items():
            mlflow.log_param(f"columns_{dtype}", count)
        
        # Missing values
        missing_counts = df.isnull().sum()
        total_missing = missing_counts.sum()
        mlflow.log_param("total_missing_values", total_missing)
        mlflow.log_param("missing_percentage", (total_missing / (len(df) * len(df.columns))) * 100)
        
        # Numeric columns statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            for col in numeric_cols[:5]:  # Log stats for first 5 numeric columns
                mlflow.log_metric(f"{col}_mean", df[col].mean())
                mlflow.log_metric(f"{col}_std", df[col].std())
                mlflow.log_metric(f"{col}_min", df[col].min())
                mlflow.log_metric(f"{col}_max", df[col].max())
    
    def _simulate_database_data(self) -> pd.DataFrame:
        """Simulate database data for demo"""
        np.random.seed(42)
        n_rows = 5000
        
        data = {
            'user_id': np.random.randint(1, 1000, n_rows),
            'product_id': np.random.randint(1, 500, n_rows),
            'rating': np.random.choice([1, 2, 3, 4, 5], n_rows, p=[0.1, 0.1, 0.2, 0.3, 0.3]),
            'timestamp': pd.date_range('2023-01-01', periods=n_rows, freq='H'),
            'category': np.random.choice(['electronics', 'books', 'clothing', 'home'], n_rows),
            'price': np.random.uniform(10, 1000, n_rows).round(2)
        }
        
        return pd.DataFrame(data)
    
    def _simulate_api_data(self) -> pd.DataFrame:
        """Simulate API data for demo"""
        np.random.seed(123)
        n_rows = 3000
        
        data = {
            'session_id': [f"session_{i}" for i in range(n_rows)],
            'user_id': np.random.randint(1, 800, n_rows),
            'page_views': np.random.randint(1, 20, n_rows),
            'duration_minutes': np.random.exponential(5, n_rows).round(2),
            'device_type': np.random.choice(['mobile', 'desktop', 'tablet'], n_rows, p=[0.6, 0.3, 0.1]),
            'conversion': np.random.choice([0, 1], n_rows, p=[0.8, 0.2])
        }
        
        return pd.DataFrame(data)
    
    def _simulate_streaming_data(self) -> pd.DataFrame:
        """Simulate streaming data batch for demo"""
        np.random.seed(456)
        n_rows = 1000
        
        data = {
            'event_id': [f"event_{i}" for i in range(n_rows)],
            'user_id': np.random.randint(1, 500, n_rows),
            'event_type': np.random.choice(['click', 'view', 'purchase', 'search'], n_rows),
            'timestamp': pd.Timestamp.now() - pd.to_timedelta(np.random.randint(0, 3600, n_rows), unit='s'),
            'value': np.random.uniform(0, 100, n_rows).round(2)
        }
        
        return pd.DataFrame(data)

def main():
    """Example usage of data ingestion pipeline"""
    pipeline = DataIngestionPipeline()
    
    # Example: Ingest simulated data
    db_data = pipeline.ingest_database_data(
        connection_string="postgresql://user:pass@localhost:5432/db",
        query="SELECT * FROM user_interactions"
    )
    
    api_data = pipeline.ingest_api_data(
        api_endpoint="https://api.example.com/user_behavior",
        params={"limit": 1000, "date": "2024-01-01"}
    )
    
    stream_data = pipeline.ingest_streaming_data(
        stream_config={"topic": "user_events", "batch_size": 1000}
    )
    
    print("Data ingestion completed successfully!")

if __name__ == "__main__":
    main()
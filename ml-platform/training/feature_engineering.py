"""
Feature Engineering Module
Advanced feature engineering with MLflow tracking
"""

import pandas as pd
import numpy as np
import mlflow
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Dict, List, Any, Tuple
import logging
from datetime import datetime
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineeringPipeline:
    """Feature engineering pipeline with MLflow integration"""
    
    def __init__(self, mlflow_tracking_uri: str = "http://mlflow:5000"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        self.scalers = {}
        self.encoders = {}
        self.feature_names = []
    
    def engineer_features(self, df: pd.DataFrame, target_column: str = None,
                         experiment_name: str = "feature_engineering") -> pd.DataFrame:
        """Main feature engineering pipeline"""
        mlflow.set_experiment(experiment_name)
        
        with mlflow.start_run(run_name=f"feature_engineering_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            logger.info("Starting feature engineering pipeline")
            
            # Log original data info
            mlflow.log_param("original_shape", df.shape)
            mlflow.log_param("original_columns", list(df.columns))
            
            # Create a copy to avoid modifying original data
            df_processed = df.copy()
            
            # Apply various feature engineering techniques
            df_processed = self._create_temporal_features(df_processed)
            df_processed = self._create_statistical_features(df_processed)
            df_processed = self._create_interaction_features(df_processed)
            df_processed = self._handle_categorical_features(df_processed)
            df_processed = self._create_aggregation_features(df_processed)
            df_processed = self._handle_missing_values(df_processed)
            df_processed = self._scale_numerical_features(df_processed, target_column)
            
            # Log final data info
            mlflow.log_param("processed_shape", df_processed.shape)
            mlflow.log_param("processed_columns", list(df_processed.columns))
            mlflow.log_param("features_added", len(df_processed.columns) - len(df.columns))
            
            # Save feature names
            self.feature_names = list(df_processed.columns)
            
            # Save processed data
            processed_path = '/tmp/processed_features.csv'
            df_processed.to_csv(processed_path, index=False)
            mlflow.log_artifact(processed_path, "processed_data")
            
            # Save preprocessing objects
            self._save_preprocessing_objects()
            
            logger.info(f"Feature engineering completed. Final shape: {df_processed.shape}")
            return df_processed
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features from datetime columns"""
        logger.info("Creating temporal features")
        
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        
        for col in datetime_cols:
            # Extract temporal components
            df[f'{col}_year'] = df[col].dt.year
            df[f'{col}_month'] = df[col].dt.month
            df[f'{col}_day'] = df[col].dt.day
            df[f'{col}_hour'] = df[col].dt.hour
            df[f'{col}_dayofweek'] = df[col].dt.dayofweek
            df[f'{col}_quarter'] = df[col].dt.quarter
            df[f'{col}_is_weekend'] = (df[col].dt.dayofweek >= 5).astype(int)
            
            # Cyclical encoding for temporal features
            df[f'{col}_month_sin'] = np.sin(2 * np.pi * df[col].dt.month / 12)
            df[f'{col}_month_cos'] = np.cos(2 * np.pi * df[col].dt.month / 12)
            df[f'{col}_hour_sin'] = np.sin(2 * np.pi * df[col].dt.hour / 24)
            df[f'{col}_hour_cos'] = np.cos(2 * np.pi * df[col].dt.hour / 24)
        
        mlflow.log_param("temporal_features_created", len(datetime_cols) * 10)
        return df
    
    def _create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create statistical features from numerical columns"""
        logger.info("Creating statistical features")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numerical_cols) > 1:
            # Cross-column statistics
            df['numerical_mean'] = df[numerical_cols].mean(axis=1)
            df['numerical_std'] = df[numerical_cols].std(axis=1)
            df['numerical_median'] = df[numerical_cols].median(axis=1)
            df['numerical_min'] = df[numerical_cols].min(axis=1)
            df['numerical_max'] = df[numerical_cols].max(axis=1)
            df['numerical_range'] = df['numerical_max'] - df['numerical_min']
            
            # Percentile features
            df['numerical_25th'] = df[numerical_cols].quantile(0.25, axis=1)
            df['numerical_75th'] = df[numerical_cols].quantile(0.75, axis=1)
            df['numerical_iqr'] = df['numerical_75th'] - df['numerical_25th']
        
        # Individual column transformations
        for col in numerical_cols:
            if df[col].min() > 0:  # Only for positive values
                df[f'{col}_log'] = np.log1p(df[col])
                df[f'{col}_sqrt'] = np.sqrt(df[col])
            
            # Binning
            df[f'{col}_binned'] = pd.cut(df[col], bins=5, labels=False)
        
        mlflow.log_param("statistical_features_created", 9 + len(numerical_cols) * 3)
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between numerical columns"""
        logger.info("Creating interaction features")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        interaction_count = 0
        
        # Create interactions for first few numerical columns to avoid explosion
        for i, col1 in enumerate(numerical_cols[:5]):
            for col2 in numerical_cols[i+1:6]:
                # Multiplicative interactions
                df[f'{col1}_x_{col2}'] = df[col1] * df[col2]
                
                # Ratio interactions (avoid division by zero)
                df[f'{col1}_div_{col2}'] = df[col1] / (df[col2] + 1e-8)
                
                interaction_count += 2
        
        mlflow.log_param("interaction_features_created", interaction_count)
        return df
    
    def _handle_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle categorical features with encoding"""
        logger.info("Handling categorical features")
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        encoding_info = {}
        
        for col in categorical_cols:
            unique_values = df[col].nunique()
            
            if unique_values <= 10:  # One-hot encode low cardinality
                # One-hot encoding
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoded = encoder.fit_transform(df[[col]])
                
                # Create column names
                feature_names = [f'{col}_{cat}' for cat in encoder.categories_[0]]
                encoded_df = pd.DataFrame(encoded, columns=feature_names, index=df.index)
                
                # Add to main dataframe
                df = pd.concat([df, encoded_df], axis=1)
                df = df.drop(col, axis=1)
                
                # Store encoder
                self.encoders[f'{col}_onehot'] = encoder
                encoding_info[col] = f"one_hot_{len(feature_names)}_features"
                
            else:  # Label encode high cardinality
                encoder = LabelEncoder()
                df[f'{col}_encoded'] = encoder.fit_transform(df[col].astype(str))
                df = df.drop(col, axis=1)
                
                # Store encoder
                self.encoders[f'{col}_label'] = encoder
                encoding_info[col] = "label_encoded"
        
        mlflow.log_param("categorical_encoding_info", str(encoding_info))
        return df
    
    def _create_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregation features based on grouping columns"""
        logger.info("Creating aggregation features")
        
        # Look for ID-like columns for grouping
        id_cols = [col for col in df.columns if 'id' in col.lower()]
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        aggregation_count = 0
        
        for id_col in id_cols[:2]:  # Limit to first 2 ID columns
            for num_col in numerical_cols[:3]:  # Limit to first 3 numerical columns
                if id_col != num_col:
                    # Group statistics
                    group_stats = df.groupby(id_col)[num_col].agg(['mean', 'std', 'count']).add_prefix(f'{id_col}_{num_col}_')
                    df = df.merge(group_stats, left_on=id_col, right_index=True, how='left')
                    aggregation_count += 3
        
        mlflow.log_param("aggregation_features_created", aggregation_count)
        return df
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values with various strategies"""
        logger.info("Handling missing values")
        
        missing_info = {}
        
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            if missing_count > 0:
                missing_percentage = (missing_count / len(df)) * 100
                
                if df[col].dtype in ['int64', 'float64']:
                    # Numerical: fill with median
                    median_value = df[col].median()
                    df[col] = df[col].fillna(median_value)
                    missing_info[col] = f"filled_with_median_{median_value}"
                else:
                    # Categorical: fill with mode
                    mode_value = df[col].mode().iloc[0] if not df[col].mode().empty else 'unknown'
                    df[col] = df[col].fillna(mode_value)
                    missing_info[col] = f"filled_with_mode_{mode_value}"
                
                # Create missing indicator
                df[f'{col}_was_missing'] = (df[col].isnull()).astype(int)
        
        mlflow.log_param("missing_values_handled", str(missing_info))
        return df
    
    def _scale_numerical_features(self, df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """Scale numerical features"""
        logger.info("Scaling numerical features")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        
        # Exclude target column from scaling
        if target_column and target_column in numerical_cols:
            numerical_cols = numerical_cols.drop(target_column)
        
        if len(numerical_cols) > 0:
            scaler = StandardScaler()
            df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
            
            # Store scaler
            self.scalers['standard_scaler'] = scaler
            
            mlflow.log_param("scaled_features", len(numerical_cols))
        
        return df
    
    def _save_preprocessing_objects(self):
        """Save preprocessing objects for later use"""
        # Save scalers
        for name, scaler in self.scalers.items():
            scaler_path = f'/tmp/{name}.joblib'
            joblib.dump(scaler, scaler_path)
            mlflow.log_artifact(scaler_path, "preprocessing_objects")
        
        # Save encoders
        for name, encoder in self.encoders.items():
            encoder_path = f'/tmp/{name}.joblib'
            joblib.dump(encoder, encoder_path)
            mlflow.log_artifact(encoder_path, "preprocessing_objects")
        
        # Save feature names
        feature_names_path = '/tmp/feature_names.txt'
        with open(feature_names_path, 'w') as f:
            for name in self.feature_names:
                f.write(f"{name}\n")
        mlflow.log_artifact(feature_names_path, "preprocessing_objects")
    
    def transform_new_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using saved preprocessing objects"""
        logger.info("Transforming new data with saved preprocessing objects")
        
        # This would load and apply saved preprocessing objects
        # Implementation would depend on the specific use case
        # For now, return the original dataframe
        return df

def main():
    """Example usage of feature engineering pipeline"""
    # Create sample data
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'user_id': np.random.randint(1, 100, n_samples),
        'product_id': np.random.randint(1, 50, n_samples),
        'rating': np.random.choice([1, 2, 3, 4, 5], n_samples),
        'price': np.random.uniform(10, 1000, n_samples),
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'timestamp': pd.date_range('2023-01-01', periods=n_samples, freq='H'),
        'target': np.random.choice([0, 1], n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Apply feature engineering
    pipeline = FeatureEngineeringPipeline()
    processed_df = pipeline.engineer_features(df, target_column='target')
    
    print(f"Original shape: {df.shape}")
    print(f"Processed shape: {processed_df.shape}")
    print("Feature engineering completed successfully!")

if __name__ == "__main__":
    main()
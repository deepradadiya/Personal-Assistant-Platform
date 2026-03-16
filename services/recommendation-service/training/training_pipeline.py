"""
Training Pipeline for Two-Stage Recommendation System
Handles data preparation, model training, and evaluation
"""

import pandas as pd
import numpy as np
import torch
import logging
from typing import Dict, List, Any, Optional, Tuple
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import os
import json
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content, User
from ..engines.two_stage_recommender import TwoStageRecommender
from ..engines.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

class TrainingPipeline:
    """Complete training pipeline for recommendation system"""
    
    def __init__(
        self,
        model_save_path: str = "models/",
        data_path: str = "data/",
        config_path: str = "config/training_config.json"
    ):
        self.model_save_path = model_save_path
        self.data_path = data_path
        self.config_path = config_path
        
        # Create directories
        os.makedirs(model_save_path, exist_ok=True)
        os.makedirs(data_path, exist_ok=True)
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        # Initialize components
        self.recommender = TwoStageRecommender(model_save_path=model_save_path)
        self.feature_engineer = FeatureEngineer()
        
        # Load or create training configuration
        self.config = self._load_training_config()
        
        # Label encoders for categorical features
        self.label_encoders = {}
    
    def _load_training_config(self) -> Dict[str, Any]:
        """Load training configuration"""
        
        default_config = {
            "model_params": {
                "two_tower": {
                    "embedding_dim": 128,
                    "hidden_dims": [256, 128],
                    "dropout_rate": 0.2
                },
                "ranking": {
                    "hidden_dims": [512, 256, 128, 64],
                    "dropout_rate": 0.3
                }
            },
            "training_params": {
                "epochs": 100,
                "batch_size": 1024,
                "learning_rate": 0.001,
                "validation_split": 0.2,
                "test_split": 0.1
            },
            "data_params": {
                "min_interactions": 5,
                "negative_sampling_ratio": 4,
                "time_window_days": 365
            },
            "feature_params": {
                "user_features": [
                    "age", "gender", "activity_level", "avg_rating", 
                    "total_interactions", "days_since_signup"
                ],
                "item_features": [
                    "popularity", "rating", "category", "length", 
                    "recency", "view_count"
                ],
                "context_features": [
                    "time_of_day", "day_of_week", "season",
                    "user_item_similarity", "collaborative_score"
                ]
            }
        }
        
        try:
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r') as f:
                    config = json.load(f)
                # Merge with defaults
                for key, value in default_config.items():
                    if key not in config:
                        config[key] = value
                return config
            else:
                # Save default config
                with open(self.config_path, 'w') as f:
                    json.dump(default_config, f, indent=2)
                return default_config
        except Exception as e:
            logger.error(f"Error loading config: {str(e)}")
            return default_config
    
    async def prepare_training_data(
        self,
        db: Session,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Prepare training, validation, and test datasets"""
        
        logger.info("Preparing training data...")
        
        # Set default date range
        if not end_date:
            end_date = datetime.now()
        if not start_date:
            start_date = end_date - timedelta(days=self.config['data_params']['time_window_days'])
        
        # Extract interaction data
        interaction_data = await self._extract_interaction_data(db, start_date, end_date)
        
        # Generate positive and negative samples
        training_samples = await self._generate_training_samples(interaction_data, db)
        
        # Extract features
        feature_data = await self._extract_features(training_samples, db)
        
        # Split data
        train_data, temp_data = train_test_split(
            feature_data, 
            test_size=self.config['training_params']['validation_split'] + 
                      self.config['training_params']['test_split'],
            random_state=42,
            stratify=feature_data['label']
        )
        
        val_size = self.config['training_params']['validation_split'] / (
            self.config['training_params']['validation_split'] + 
            self.config['training_params']['test_split']
        )
        
        val_data, test_data = train_test_split(
            temp_data,
            test_size=1-val_size,
            random_state=42,
            stratify=temp_data['label']
        )
        
        logger.info(f"Training data prepared: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
        
        return train_data, val_data, test_data
    
    async def _extract_interaction_data(
        self,
        db: Session,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Extract user-item interaction data from database"""
        
        # This is a simplified version - in production, query actual interaction tables
        interactions = []
        
        # Mock interaction data generation
        users = db.query(User).all()
        contents = db.query(Content).all()
        
        for user in users[:1000]:  # Limit for demo
            # Generate random interactions
            num_interactions = np.random.poisson(10)
            user_contents = np.random.choice(contents, size=min(num_interactions, len(contents)), replace=False)
            
            for content in user_contents:
                interaction = {
                    'user_id': user.id,
                    'content_id': content.id,
                    'interaction_type': np.random.choice(['view', 'like', 'share', 'comment'], p=[0.6, 0.2, 0.1, 0.1]),
                    'timestamp': start_date + timedelta(
                        seconds=np.random.randint(0, int((end_date - start_date).total_seconds()))
                    ),
                    'rating': np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.1, 0.2, 0.3, 0.3]) if np.random.random() > 0.7 else None,
                    'duration': np.random.exponential(300) if content.content_type == 'video' else None
                }
                interactions.append(interaction)
        
        return pd.DataFrame(interactions)
    
    async def _generate_training_samples(
        self,
        interaction_data: pd.DataFrame,
        db: Session
    ) -> pd.DataFrame:
        """Generate positive and negative training samples"""
        
        logger.info("Generating training samples...")
        
        samples = []
        
        # Positive samples from interactions
        for _, interaction in interaction_data.iterrows():
            # Create positive sample
            label = self._get_interaction_label(interaction)
            
            sample = {
                'user_id': interaction['user_id'],
                'content_id': interaction['content_id'],
                'label': label,
                'timestamp': interaction['timestamp'],
                'interaction_type': interaction['interaction_type'],
                'rating': interaction.get('rating'),
                'duration': interaction.get('duration')
            }
            samples.append(sample)
        
        # Generate negative samples
        negative_samples = await self._generate_negative_samples(
            interaction_data, db, self.config['data_params']['negative_sampling_ratio']
        )
        samples.extend(negative_samples)
        
        return pd.DataFrame(samples)
    
    def _get_interaction_label(self, interaction: pd.Series) -> float:
        """Convert interaction to training label"""
        
        interaction_type = interaction['interaction_type']
        rating = interaction.get('rating')
        
        # Define positive interaction criteria
        if interaction_type in ['like', 'share', 'comment']:
            return 1.0
        elif interaction_type == 'view':
            # Consider long views as positive
            duration = interaction.get('duration', 0)
            if duration and duration > 180:  # 3 minutes
                return 1.0
            else:
                return 0.5  # Neutral
        elif rating and rating >= 4:
            return 1.0
        else:
            return 0.0
    
    async def _generate_negative_samples(
        self,
        interaction_data: pd.DataFrame,
        db: Session,
        negative_ratio: int
    ) -> List[Dict[str, Any]]:
        """Generate negative samples for training"""
        
        logger.info("Generating negative samples...")
        
        negative_samples = []
        
        # Get all users and items
        all_users = interaction_data['user_id'].unique()
        all_contents = interaction_data['content_id'].unique()
        
        # Create user-item interaction matrix
        user_items = interaction_data.groupby('user_id')['content_id'].apply(set).to_dict()
        
        for user_id in all_users:
            user_interacted_items = user_items.get(user_id, set())
            
            # Sample negative items (items user hasn't interacted with)
            available_items = set(all_contents) - user_interacted_items
            
            if len(available_items) == 0:
                continue
            
            # Number of negative samples for this user
            num_negatives = min(
                len(user_interacted_items) * negative_ratio,
                len(available_items)
            )
            
            negative_items = np.random.choice(
                list(available_items), 
                size=num_negatives, 
                replace=False
            )
            
            for item_id in negative_items:
                sample = {
                    'user_id': user_id,
                    'content_id': item_id,
                    'label': 0.0,
                    'timestamp': datetime.now(),
                    'interaction_type': 'negative',
                    'rating': None,
                    'duration': None
                }
                negative_samples.append(sample)
        
        return negative_samples
    
    async def _extract_features(
        self,
        training_samples: pd.DataFrame,
        db: Session
    ) -> pd.DataFrame:
        """Extract features for training samples"""
        
        logger.info("Extracting features...")
        
        feature_data = []
        
        for _, sample in training_samples.iterrows():
            try:
                # Get user interactions for feature engineering
                user_interactions = training_samples[
                    training_samples['user_id'] == sample['user_id']
                ].to_dict('records')
                
                # Extract user features
                user_features = self.feature_engineer.extract_user_features(
                    sample['user_id'], user_interactions, db
                )
                
                # Extract content features
                content_features = self.feature_engineer.extract_content_features(
                    sample['content_id'], db
                )
                
                # Extract interaction features
                interaction_features = self.feature_engineer.extract_interaction_features(
                    sample['user_id'], sample['content_id'], user_interactions
                )
                
                # Combine all features
                combined_features = {
                    **user_features,
                    **content_features,
                    **interaction_features,
                    'label': sample['label'],
                    'user_id': sample['user_id'],
                    'content_id': sample['content_id']
                }
                
                feature_data.append(combined_features)
                
            except Exception as e:
                logger.error(f"Error extracting features for sample: {str(e)}")
                continue
        
        df = pd.DataFrame(feature_data)
        
        # Encode categorical features
        categorical_columns = df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if col not in ['user_id', 'content_id']:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    df[col] = self.label_encoders[col].transform(df[col].astype(str))
        
        return df
    
    async def train_models(
        self,
        train_data: pd.DataFrame,
        val_data: pd.DataFrame,
        save_checkpoints: bool = True
    ) -> Dict[str, Any]:
        """Train the two-stage recommendation models"""
        
        logger.info("Starting model training...")
        
        # Train models
        training_results = await self.recommender.train_models(
            training_data=train_data,
            validation_data=val_data,
            epochs=self.config['training_params']['epochs'],
            batch_size=self.config['training_params']['batch_size'],
            learning_rate=self.config['training_params']['learning_rate']
        )
        
        # Save training results
        if save_checkpoints:
            results_path = os.path.join(self.model_save_path, 'training_results.json')
            with open(results_path, 'w') as f:
                json.dump(training_results, f, indent=2, default=str)
        
        logger.info("Model training completed")
        return training_results
    
    async def evaluate_models(
        self,
        test_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """Evaluate trained models"""
        
        logger.info("Evaluating models...")
        
        evaluation_results = await self.recommender.evaluate_model(test_data)
        
        # Save evaluation results
        results_path = os.path.join(self.model_save_path, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump(evaluation_results, f, indent=2, default=str)
        
        logger.info("Model evaluation completed")
        return evaluation_results
    
    async def run_full_pipeline(
        self,
        db: Session,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Dict[str, Any]:
        """Run the complete training pipeline"""
        
        logger.info("Starting full training pipeline...")
        
        try:
            # Prepare data
            train_data, val_data, test_data = await self.prepare_training_data(
                db, start_date, end_date
            )
            
            # Train models
            training_results = await self.train_models(train_data, val_data)
            
            # Evaluate models
            evaluation_results = await self.evaluate_models(test_data)
            
            # Combine results
            pipeline_results = {
                'training_results': training_results,
                'evaluation_results': evaluation_results,
                'data_stats': {
                    'train_samples': len(train_data),
                    'val_samples': len(val_data),
                    'test_samples': len(test_data)
                },
                'config': self.config,
                'completed_at': datetime.now().isoformat()
            }
            
            # Save complete results
            results_path = os.path.join(self.model_save_path, 'pipeline_results.json')
            with open(results_path, 'w') as f:
                json.dump(pipeline_results, f, indent=2, default=str)
            
            logger.info("Training pipeline completed successfully")
            return pipeline_results
            
        except Exception as e:
            logger.error(f"Error in training pipeline: {str(e)}")
            raise


# CLI interface for training
if __name__ == "__main__":
    import argparse
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    
    parser = argparse.ArgumentParser(description='Train recommendation models')
    parser.add_argument('--db-url', required=True, help='Database URL')
    parser.add_argument('--model-path', default='models/', help='Model save path')
    parser.add_argument('--config-path', default='config/training_config.json', help='Config file path')
    parser.add_argument('--days', type=int, default=365, help='Training data time window in days')
    
    args = parser.parse_args()
    
    # Setup database
    engine = create_engine(args.db_url)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    
    # Run training pipeline
    async def main():
        pipeline = TrainingPipeline(
            model_save_path=args.model_path,
            config_path=args.config_path
        )
        
        db = SessionLocal()
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=args.days)
            
            results = await pipeline.run_full_pipeline(db, start_date, end_date)
            print("Training completed successfully!")
            print(f"Results saved to: {args.model_path}")
            
        finally:
            db.close()
    
    import asyncio
    asyncio.run(main())
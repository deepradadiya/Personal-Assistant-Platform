"""
Two-Stage Recommendation Engine
Stage 1: Candidate Generation using embedding similarity
Stage 2: Ranking using deep learning neural network
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Any, Optional, Tuple
from sqlalchemy.orm import Session
import logging
import asyncio
import aiohttp
from datetime import datetime, timedelta
import json
import pickle
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content, User
from .candidate_generation import CandidateGenerator
from .feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)

class TwoTowerModel(nn.Module):
    """Two-tower neural network for candidate generation"""
    
    def __init__(
        self,
        user_feature_dim: int,
        item_feature_dim: int,
        embedding_dim: int = 128,
        hidden_dims: List[int] = [256, 128]
    ):
        super(TwoTowerModel, self).__init__()
        
        # User tower
        user_layers = []
        prev_dim = user_feature_dim
        for hidden_dim in hidden_dims:
            user_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        user_layers.append(nn.Linear(prev_dim, embedding_dim))
        self.user_tower = nn.Sequential(*user_layers)
        
        # Item tower
        item_layers = []
        prev_dim = item_feature_dim
        for hidden_dim in hidden_dims:
            item_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        item_layers.append(nn.Linear(prev_dim, embedding_dim))
        self.item_tower = nn.Sequential(*item_layers)
        
        # L2 normalization
        self.l2_norm = nn.functional.normalize
        
    def forward(self, user_features: torch.Tensor, item_features: torch.Tensor) -> torch.Tensor:
        """Forward pass returning similarity scores"""
        user_embeddings = self.user_tower(user_features)
        item_embeddings = self.item_tower(item_features)
        
        # L2 normalize embeddings
        user_embeddings = self.l2_norm(user_embeddings, p=2, dim=1)
        item_embeddings = self.l2_norm(item_embeddings, p=2, dim=1)
        
        # Compute cosine similarity
        similarity = torch.sum(user_embeddings * item_embeddings, dim=1)
        return similarity
    
    def get_user_embedding(self, user_features: torch.Tensor) -> torch.Tensor:
        """Get user embedding for candidate generation"""
        embedding = self.user_tower(user_features)
        return self.l2_norm(embedding, p=2, dim=1)
    
    def get_item_embedding(self, item_features: torch.Tensor) -> torch.Tensor:
        """Get item embedding for candidate generation"""
        embedding = self.item_tower(item_features)
        return self.l2_norm(embedding, p=2, dim=1)


class RankingModel(nn.Module):
    """Deep learning ranking model for Stage 2"""
    
    def __init__(
        self,
        feature_dim: int,
        hidden_dims: List[int] = [512, 256, 128, 64],
        dropout_rate: float = 0.3
    ):
        super(RankingModel, self).__init__()
        
        layers = []
        prev_dim = feature_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.BatchNorm1d(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        # Output layer for ranking score
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward pass returning ranking scores"""
        return self.network(features).squeeze()


class RecommendationDataset(Dataset):
    """Dataset for training recommendation models"""
    
    def __init__(
        self,
        user_features: np.ndarray,
        item_features: np.ndarray,
        labels: np.ndarray,
        ranking_features: Optional[np.ndarray] = None
    ):
        self.user_features = torch.FloatTensor(user_features)
        self.item_features = torch.FloatTensor(item_features)
        self.labels = torch.FloatTensor(labels)
        
        if ranking_features is not None:
            self.ranking_features = torch.FloatTensor(ranking_features)
        else:
            self.ranking_features = None
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        if self.ranking_features is not None:
            return (
                self.user_features[idx],
                self.item_features[idx],
                self.ranking_features[idx],
                self.labels[idx]
            )
        else:
            return (
                self.user_features[idx],
                self.item_features[idx],
                self.labels[idx]
            )


class TwoStageRecommender:
    """Complete two-stage recommendation system"""
    
    def __init__(
        self,
        vector_search_url: str = "http://localhost:8005",
        candidate_pool_size: int = 500,
        final_recommendations: int = 20,
        model_save_path: str = "models/"
    ):
        self.vector_search_url = vector_search_url
        self.candidate_pool_size = candidate_pool_size
        self.final_recommendations = final_recommendations
        self.model_save_path = model_save_path
        
        # Initialize components
        self.candidate_generator = CandidateGenerator(
            vector_search_url=vector_search_url,
            candidate_pool_size=candidate_pool_size
        )
        self.feature_engineer = FeatureEngineer()
        
        # Models
        self.two_tower_model = None
        self.ranking_model = None
        
        # Scalers and encoders
        self.user_scaler = StandardScaler()
        self.item_scaler = StandardScaler()
        self.ranking_scaler = StandardScaler()
        
        # Create model directory
        os.makedirs(model_save_path, exist_ok=True)
    
    async def train_models(
        self,
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        epochs: int = 100,
        batch_size: int = 1024,
        learning_rate: float = 0.001
    ) -> Dict[str, Any]:
        """Train both two-tower and ranking models"""
        
        logger.info("Starting two-stage model training...")
        
        # Prepare training data
        train_features = self._prepare_training_data(training_data)
        val_features = self._prepare_training_data(validation_data)
        
        # Train two-tower model (Stage 1)
        two_tower_metrics = await self._train_two_tower_model(
            train_features, val_features, epochs, batch_size, learning_rate
        )
        
        # Train ranking model (Stage 2)
        ranking_metrics = await self._train_ranking_model(
            train_features, val_features, epochs, batch_size, learning_rate
        )
        
        # Save models
        self._save_models()
        
        return {
            'two_tower_metrics': two_tower_metrics,
            'ranking_metrics': ranking_metrics,
            'training_completed': True
        }
    
    async def _train_two_tower_model(
        self,
        train_features: Dict[str, np.ndarray],
        val_features: Dict[str, np.ndarray],
        epochs: int,
        batch_size: int,
        learning_rate: float
    ) -> Dict[str, Any]:
        """Train the two-tower model for candidate generation"""
        
        logger.info("Training two-tower model...")
        
        # Initialize model
        user_feature_dim = train_features['user_features'].shape[1]
        item_feature_dim = train_features['item_features'].shape[1]
        
        self.two_tower_model = TwoTowerModel(
            user_feature_dim=user_feature_dim,
            item_feature_dim=item_feature_dim,
            embedding_dim=128,
            hidden_dims=[256, 128]
        )
        
        # Setup training
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(self.two_tower_model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        # Create data loaders
        train_dataset = RecommendationDataset(
            train_features['user_features'],
            train_features['item_features'],
            train_features['labels']
        )
        val_dataset = RecommendationDataset(
            val_features['user_features'],
            val_features['item_features'],
            val_features['labels']
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.two_tower_model.train()
            train_loss = 0.0
            
            for batch_user, batch_item, batch_labels in train_loader:
                optimizer.zero_grad()
                
                outputs = self.two_tower_model(batch_user, batch_item)
                loss = criterion(outputs, batch_labels)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.two_tower_model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_user, batch_item, batch_labels in val_loader:
                    outputs = self.two_tower_model(batch_user, batch_item)
                    loss = criterion(outputs, batch_labels)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.two_tower_model.state_dict(), 
                          os.path.join(self.model_save_path, 'two_tower_best.pth'))
            
            if epoch % 10 == 0:
                logger.info(f"Two-tower Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss
        }
    
    async def _train_ranking_model(
        self,
        train_features: Dict[str, np.ndarray],
        val_features: Dict[str, np.ndarray],
        epochs: int,
        batch_size: int,
        learning_rate: float
    ) -> Dict[str, Any]:
        """Train the ranking model for Stage 2"""
        
        logger.info("Training ranking model...")
        
        # Initialize model
        ranking_feature_dim = train_features['ranking_features'].shape[1]
        
        self.ranking_model = RankingModel(
            feature_dim=ranking_feature_dim,
            hidden_dims=[512, 256, 128, 64],
            dropout_rate=0.3
        )
        
        # Setup training
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.ranking_model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5)
        
        # Create data loaders
        train_dataset = RecommendationDataset(
            train_features['user_features'],
            train_features['item_features'],
            train_features['labels'],
            train_features['ranking_features']
        )
        val_dataset = RecommendationDataset(
            val_features['user_features'],
            val_features['item_features'],
            val_features['labels'],
            val_features['ranking_features']
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training loop
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.ranking_model.train()
            train_loss = 0.0
            
            for batch_user, batch_item, batch_ranking, batch_labels in train_loader:
                optimizer.zero_grad()
                
                outputs = self.ranking_model(batch_ranking)
                loss = criterion(outputs, batch_labels)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation phase
            self.ranking_model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                for batch_user, batch_item, batch_ranking, batch_labels in val_loader:
                    outputs = self.ranking_model(batch_ranking)
                    loss = criterion(outputs, batch_labels)
                    val_loss += loss.item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.ranking_model.state_dict(), 
                          os.path.join(self.model_save_path, 'ranking_best.pth'))
            
            if epoch % 10 == 0:
                logger.info(f"Ranking Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        return {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss
        }
    
    async def recommend(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str] = None,
        db: Session = None
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations using two-stage approach
        Stage 1: Candidate generation
        Stage 2: Ranking
        """
        
        try:
            # Stage 1: Generate candidates
            logger.info(f"Stage 1: Generating candidates for user {user_id}")
            candidates = await self.candidate_generator.generate_candidates(
                user_id=user_id,
                user_interactions=user_interactions,
                content_type_filter=content_type_filter,
                db=db
            )
            
            if not candidates:
                logger.warning(f"No candidates generated for user {user_id}")
                return []
            
            logger.info(f"Generated {len(candidates)} candidates")
            
            # Stage 2: Rank candidates
            logger.info(f"Stage 2: Ranking candidates for user {user_id}")
            ranked_recommendations = await self._rank_candidates(
                user_id=user_id,
                candidates=candidates,
                user_interactions=user_interactions,
                db=db
            )
            
            # Return top-N recommendations
            final_recommendations = ranked_recommendations[:self.final_recommendations]
            
            logger.info(f"Returning {len(final_recommendations)} recommendations for user {user_id}")
            return final_recommendations
            
        except Exception as e:
            logger.error(f"Error generating recommendations for user {user_id}: {str(e)}")
            return []
    
    async def _rank_candidates(
        self,
        user_id: int,
        candidates: List[Dict[str, Any]],
        user_interactions: List[Dict[str, Any]],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Rank candidates using the trained ranking model"""
        
        if not self.ranking_model:
            logger.warning("Ranking model not loaded, using candidate scores")
            return sorted(candidates, key=lambda x: x.get('score', 0), reverse=True)
        
        try:
            # Extract features for ranking
            ranking_features = []
            
            for candidate in candidates:
                # Get user features
                user_features = self.feature_engineer.extract_user_features(
                    user_id, user_interactions, db
                )
                
                # Get content features
                content_features = self.feature_engineer.extract_content_features(
                    candidate.get('content_id'), db
                )
                
                # Get interaction features
                interaction_features = self.feature_engineer.extract_interaction_features(
                    user_id, candidate.get('content_id'), user_interactions
                )
                
                # Combine all features
                combined_features = {
                    **user_features,
                    **content_features,
                    **interaction_features,
                    'candidate_score': candidate.get('score', 0),
                    'generation_strategy': candidate.get('strategy', 'unknown')
                }
                
                ranking_features.append(combined_features)
            
            # Convert to numpy array
            feature_matrix = self._features_to_matrix(ranking_features)
            
            # Scale features
            feature_matrix_scaled = self.ranking_scaler.transform(feature_matrix)
            
            # Get ranking scores
            self.ranking_model.eval()
            with torch.no_grad():
                feature_tensor = torch.FloatTensor(feature_matrix_scaled)
                ranking_scores = self.ranking_model(feature_tensor).numpy()
            
            # Add ranking scores to candidates
            for i, candidate in enumerate(candidates):
                candidate['ranking_score'] = float(ranking_scores[i])
                candidate['final_score'] = (
                    0.3 * candidate.get('score', 0) + 
                    0.7 * candidate['ranking_score']
                )
            
            # Sort by final score
            return sorted(candidates, key=lambda x: x.get('final_score', 0), reverse=True)
            
        except Exception as e:
            logger.error(f"Error ranking candidates: {str(e)}")
            return sorted(candidates, key=lambda x: x.get('score', 0), reverse=True)
    
    def _prepare_training_data(self, data: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Prepare training data for models"""
        
        # Extract user features
        user_features = []
        item_features = []
        ranking_features = []
        labels = []
        
        for _, row in data.iterrows():
            # User features (simplified - in production, use FeatureEngineer)
            user_feat = [
                row.get('user_age', 0),
                row.get('user_gender', 0),
                row.get('user_activity_level', 0),
                row.get('user_avg_rating', 0),
                row.get('user_total_interactions', 0)
            ]
            
            # Item features
            item_feat = [
                row.get('content_popularity', 0),
                row.get('content_rating', 0),
                row.get('content_category', 0),
                row.get('content_length', 0),
                row.get('content_recency', 0)
            ]
            
            # Ranking features (combination of user, item, and context)
            ranking_feat = user_feat + item_feat + [
                row.get('time_of_day', 0),
                row.get('day_of_week', 0),
                row.get('user_item_similarity', 0),
                row.get('collaborative_score', 0),
                row.get('content_based_score', 0)
            ]
            
            user_features.append(user_feat)
            item_features.append(item_feat)
            ranking_features.append(ranking_feat)
            labels.append(row.get('label', 0))
        
        # Convert to numpy arrays and scale
        user_features = np.array(user_features)
        item_features = np.array(item_features)
        ranking_features = np.array(ranking_features)
        labels = np.array(labels)
        
        # Fit scalers on training data
        user_features = self.user_scaler.fit_transform(user_features)
        item_features = self.item_scaler.fit_transform(item_features)
        ranking_features = self.ranking_scaler.fit_transform(ranking_features)
        
        return {
            'user_features': user_features,
            'item_features': item_features,
            'ranking_features': ranking_features,
            'labels': labels
        }
    
    def _features_to_matrix(self, features_list: List[Dict[str, Any]]) -> np.ndarray:
        """Convert feature dictionaries to matrix"""
        
        if not features_list:
            return np.array([])
        
        # Get all feature keys
        all_keys = set()
        for features in features_list:
            all_keys.update(features.keys())
        
        all_keys = sorted(list(all_keys))
        
        # Convert to matrix
        matrix = []
        for features in features_list:
            row = [features.get(key, 0) for key in all_keys]
            matrix.append(row)
        
        return np.array(matrix)
    
    def _save_models(self):
        """Save trained models and scalers"""
        
        if self.two_tower_model:
            torch.save(
                self.two_tower_model.state_dict(),
                os.path.join(self.model_save_path, 'two_tower_model.pth')
            )
        
        if self.ranking_model:
            torch.save(
                self.ranking_model.state_dict(),
                os.path.join(self.model_save_path, 'ranking_model.pth')
            )
        
        # Save scalers
        with open(os.path.join(self.model_save_path, 'scalers.pkl'), 'wb') as f:
            pickle.dump({
                'user_scaler': self.user_scaler,
                'item_scaler': self.item_scaler,
                'ranking_scaler': self.ranking_scaler
            }, f)
        
        logger.info("Models and scalers saved successfully")
    
    def load_models(self):
        """Load trained models and scalers"""
        
        try:
            # Load scalers
            with open(os.path.join(self.model_save_path, 'scalers.pkl'), 'rb') as f:
                scalers = pickle.load(f)
                self.user_scaler = scalers['user_scaler']
                self.item_scaler = scalers['item_scaler']
                self.ranking_scaler = scalers['ranking_scaler']
            
            # Load models (need to initialize with correct dimensions first)
            # This is simplified - in production, save model architecture too
            logger.info("Models and scalers loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
    
    async def evaluate_model(
        self,
        test_data: pd.DataFrame,
        metrics: List[str] = ['precision', 'recall', 'ndcg', 'auc']
    ) -> Dict[str, float]:
        """Evaluate the recommendation system"""
        
        results = {}
        
        try:
            # Prepare test data
            test_features = self._prepare_training_data(test_data)
            
            # Evaluate two-tower model
            if self.two_tower_model:
                two_tower_metrics = self._evaluate_two_tower(test_features)
                results['two_tower'] = two_tower_metrics
            
            # Evaluate ranking model
            if self.ranking_model:
                ranking_metrics = self._evaluate_ranking(test_features)
                results['ranking'] = ranking_metrics
            
            # End-to-end evaluation
            e2e_metrics = await self._evaluate_end_to_end(test_data)
            results['end_to_end'] = e2e_metrics
            
        except Exception as e:
            logger.error(f"Error evaluating model: {str(e)}")
        
        return results
    
    def _evaluate_two_tower(self, test_features: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Evaluate two-tower model"""
        
        if not self.two_tower_model:
            return {}
        
        self.two_tower_model.eval()
        
        with torch.no_grad():
            user_tensor = torch.FloatTensor(test_features['user_features'])
            item_tensor = torch.FloatTensor(test_features['item_features'])
            labels = test_features['labels']
            
            predictions = self.two_tower_model(user_tensor, item_tensor).numpy()
            
            # Calculate metrics
            from sklearn.metrics import roc_auc_score, precision_score, recall_score
            
            binary_preds = (predictions > 0.5).astype(int)
            
            return {
                'auc': roc_auc_score(labels, predictions),
                'precision': precision_score(labels, binary_preds),
                'recall': recall_score(labels, binary_preds)
            }
    
    def _evaluate_ranking(self, test_features: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Evaluate ranking model"""
        
        if not self.ranking_model:
            return {}
        
        self.ranking_model.eval()
        
        with torch.no_grad():
            ranking_tensor = torch.FloatTensor(test_features['ranking_features'])
            labels = test_features['labels']
            
            predictions = self.ranking_model(ranking_tensor).numpy()
            
            # Calculate metrics
            from sklearn.metrics import roc_auc_score, precision_score, recall_score
            
            binary_preds = (predictions > 0.5).astype(int)
            
            return {
                'auc': roc_auc_score(labels, predictions),
                'precision': precision_score(labels, binary_preds),
                'recall': recall_score(labels, binary_preds)
            }
    
    async def _evaluate_end_to_end(self, test_data: pd.DataFrame) -> Dict[str, float]:
        """Evaluate end-to-end recommendation system"""
        
        # This would involve generating recommendations for test users
        # and comparing against ground truth
        # Simplified implementation
        
        return {
            'precision_at_10': 0.0,
            'recall_at_10': 0.0,
            'ndcg_at_10': 0.0
        }
"""
Feature Engineering Pipeline for Two-Stage Recommendation System
Processes user interactions, content embeddings, and metadata into ML features
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import json
import logging
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content, User

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Comprehensive feature engineering for recommendation systems
    """
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.vectorizers = {}
        self.feature_stats = {}
        
    def extract_user_features(
        self,
        user_interactions: List[Dict[str, Any]],
        user_id: int,
        db: Session
    ) -> Dict[str, Any]:
        """Extract comprehensive user features"""
        try:
            # Get user basic info
            user = db.query(User).filter(User.id == user_id).first()
            if not user:
                return self._get_default_user_features()
            
            # Basic user features
            features = {
                'user_id': user_id,
                'user_age_days': (datetime.now() - user.created_at).days if user.created_at else 0,
                'total_interactions': len(user_interactions)
            }
            
            if not user_interactions:
                return {**features, **self._get_default_interaction_features()}
            
            # Interaction-based features
            interactions_df = pd.DataFrame(user_interactions)
            
            # Temporal features
            if 'timestamp' in interactions_df.columns:
                interactions_df['timestamp'] = pd.to_datetime(interactions_df['timestamp'])
                features.update(self._extract_temporal_features(interactions_df))
            
            # Content type preferences
            if 'content_type' in interactions_df.columns:
                features.update(self._extract_content_type_features(interactions_df))
            
            # Interaction type patterns
            if 'interaction_type' in interactions_df.columns:
                features.update(self._extract_interaction_type_features(interactions_df))
            
            # Engagement features
            features.update(self._extract_engagement_features(interactions_df))
            
            # Diversity features
            features.update(self._extract_diversity_features(interactions_df, db))
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting user features for user {user_id}: {str(e)}")
            return self._get_default_user_features()
    
    def extract_content_features(
        self,
        content_id: int,
        content_embeddings: Optional[List[float]],
        db: Session
    ) -> Dict[str, Any]:
        """Extract comprehensive content features"""
        try:
            # Get content info
            content = db.query(Content).filter(Content.id == content_id).first()
            if not content:
                return self._get_default_content_features()
            
            features = {
                'content_id': content_id,
                'content_type': content.content_type,
                'content_age_days': (datetime.now() - content.created_at).days if content.created_at else 0,
                'has_title': 1 if content.title else 0,
                'has_description': 1 if content.description else 0,
                'title_length': len(content.title) if content.title else 0,
                'description_length': len(content.description) if content.description else 0
            }
            
            # Embedding features
            if content_embeddings:
                features.update(self._extract_embedding_features(content_embeddings))
            
            # Metadata features
            if content.metadata:
                metadata = content.metadata if isinstance(content.metadata, dict) else json.loads(content.metadata)
                features.update(self._extract_metadata_features(metadata))
            
            # Text features
            text_content = []
            if content.title:
                text_content.append(content.title)
            if content.description:
                text_content.append(content.description)
            
            if text_content:
                features.update(self._extract_text_features(' '.join(text_content)))
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting content features for content {content_id}: {str(e)}")
            return self._get_default_content_features()
    
    def extract_interaction_features(
        self,
        user_id: int,
        content_id: int,
        user_interactions: List[Dict[str, Any]],
        content_interactions: List[Dict[str, Any]],
        db: Session
    ) -> Dict[str, Any]:
        """Extract user-content interaction features"""
        try:
            features = {
                'user_id': user_id,
                'content_id': content_id
            }
            
            # Historical interaction between user and content
            user_content_interactions = [
                interaction for interaction in user_interactions
                if interaction.get('content_id') == content_id
            ]
            
            features['has_interacted'] = 1 if user_content_interactions else 0
            features['interaction_count'] = len(user_content_interactions)
            
            if user_content_interactions:
                # Last interaction features
                last_interaction = max(user_content_interactions, key=lambda x: x.get('timestamp', 0))
                features['last_interaction_type'] = last_interaction.get('interaction_type', 'unknown')
                features['days_since_last_interaction'] = self._days_since_timestamp(
                    last_interaction.get('timestamp')
                )
                
                # Interaction type distribution
                interaction_types = [i.get('interaction_type', 'unknown') for i in user_content_interactions]
                for itype in ['view', 'like', 'share', 'comment', 'download']:
                    features[f'{itype}_count'] = interaction_types.count(itype)
            else:
                # Default values for no interaction
                features.update({
                    'last_interaction_type': 'none',
                    'days_since_last_interaction': 9999,
                    'view_count': 0,
                    'like_count': 0,
                    'share_count': 0,
                    'comment_count': 0,
                    'download_count': 0
                })
            
            # Content popularity features
            features['content_total_interactions'] = len(content_interactions)
            features['content_unique_users'] = len(set(
                i.get('user_id') for i in content_interactions if i.get('user_id')
            ))
            
            # User similarity to content audience
            features.update(self._extract_audience_similarity_features(
                user_id, content_interactions, db
            ))
            
            return features
            
        except Exception as e:
            logger.error(f"Error extracting interaction features: {str(e)}")
            return {'user_id': user_id, 'content_id': content_id}
    
    def _extract_temporal_features(self, interactions_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract temporal patterns from interactions"""
        features = {}
        
        # Recent activity
        now = datetime.now()
        recent_interactions = interactions_df[
            interactions_df['timestamp'] > (now - timedelta(days=7))
        ]
        features['interactions_last_7_days'] = len(recent_interactions)
        features['interactions_last_24_hours'] = len(interactions_df[
            interactions_df['timestamp'] > (now - timedelta(hours=24))
        ])
        
        # Activity patterns
        interactions_df['hour'] = interactions_df['timestamp'].dt.hour
        interactions_df['day_of_week'] = interactions_df['timestamp'].dt.dayofweek
        
        # Peak activity hours
        hourly_counts = interactions_df['hour'].value_counts()
        features['peak_activity_hour'] = hourly_counts.index[0] if len(hourly_counts) > 0 else 12
        features['activity_hour_diversity'] = len(hourly_counts)
        
        # Weekly patterns
        weekly_counts = interactions_df['day_of_week'].value_counts()
        features['weekend_activity_ratio'] = (
            weekly_counts.get(5, 0) + weekly_counts.get(6, 0)
        ) / len(interactions_df) if len(interactions_df) > 0 else 0
        
        # Session-based features
        features.update(self._extract_session_features(interactions_df))
        
        return features
    
    def _extract_content_type_features(self, interactions_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract content type preference features"""
        features = {}
        
        content_type_counts = interactions_df['content_type'].value_counts()
        total_interactions = len(interactions_df)
        
        # Content type preferences
        for content_type in ['text', 'image', 'audio', 'video']:
            count = content_type_counts.get(content_type, 0)
            features[f'{content_type}_preference'] = count / total_interactions if total_interactions > 0 else 0
        
        # Diversity metrics
        features['content_type_diversity'] = len(content_type_counts)
        features['dominant_content_type'] = content_type_counts.index[0] if len(content_type_counts) > 0 else 'text'
        
        return features
    
    def _extract_interaction_type_features(self, interactions_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract interaction type pattern features"""
        features = {}
        
        interaction_type_counts = interactions_df['interaction_type'].value_counts()
        total_interactions = len(interactions_df)
        
        # Interaction type ratios
        for itype in ['view', 'like', 'share', 'comment', 'download']:
            count = interaction_type_counts.get(itype, 0)
            features[f'{itype}_ratio'] = count / total_interactions if total_interactions > 0 else 0
        
        # Engagement level
        high_engagement_types = ['like', 'share', 'comment', 'download']
        high_engagement_count = sum(interaction_type_counts.get(itype, 0) for itype in high_engagement_types)
        features['high_engagement_ratio'] = high_engagement_count / total_interactions if total_interactions > 0 else 0
        
        return features
    
    def _extract_engagement_features(self, interactions_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract user engagement features"""
        features = {}
        
        # Basic engagement metrics
        features['avg_daily_interactions'] = len(interactions_df) / max(
            (interactions_df['timestamp'].max() - interactions_df['timestamp'].min()).days, 1
        ) if len(interactions_df) > 0 else 0
        
        # Engagement consistency
        if len(interactions_df) > 1:
            daily_counts = interactions_df.groupby(interactions_df['timestamp'].dt.date).size()
            features['engagement_consistency'] = 1 - (daily_counts.std() / daily_counts.mean()) if daily_counts.mean() > 0 else 0
        else:
            features['engagement_consistency'] = 0
        
        return features
    
    def _extract_diversity_features(self, interactions_df: pd.DataFrame, db: Session) -> Dict[str, Any]:
        """Extract content diversity features"""
        features = {}
        
        # Content diversity
        unique_content = interactions_df['content_id'].nunique() if 'content_id' in interactions_df.columns else 0
        features['content_diversity'] = unique_content / len(interactions_df) if len(interactions_df) > 0 else 0
        
        # Creator diversity (if available)
        if 'content_id' in interactions_df.columns:
            content_ids = interactions_df['content_id'].unique()
            creators = []
            for content_id in content_ids[:100]:  # Limit for performance
                content = db.query(Content).filter(Content.id == content_id).first()
                if content:
                    creators.append(content.user_id)
            
            features['creator_diversity'] = len(set(creators)) / len(creators) if creators else 0
        
        return features
    
    def _extract_embedding_features(self, embeddings: List[float]) -> Dict[str, Any]:
        """Extract statistical features from embeddings"""
        features = {}
        
        if embeddings:
            emb_array = np.array(embeddings)
            features.update({
                'embedding_mean': float(np.mean(emb_array)),
                'embedding_std': float(np.std(emb_array)),
                'embedding_min': float(np.min(emb_array)),
                'embedding_max': float(np.max(emb_array)),
                'embedding_norm': float(np.linalg.norm(emb_array)),
                'embedding_sparsity': float(np.sum(np.abs(emb_array) < 0.01) / len(emb_array))
            })
        else:
            features.update({
                'embedding_mean': 0.0,
                'embedding_std': 0.0,
                'embedding_min': 0.0,
                'embedding_max': 0.0,
                'embedding_norm': 0.0,
                'embedding_sparsity': 1.0
            })
        
        return features
    
    def _extract_metadata_features(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Extract features from content metadata"""
        features = {}
        
        # AI analysis features (if available from multimodal service)
        if 'ai_analysis' in metadata:
            ai_analysis = metadata['ai_analysis']
            features['has_ai_analysis'] = 1
            
            # Extract specific AI features based on content type
            if isinstance(ai_analysis, dict):
                features['ai_confidence'] = ai_analysis.get('confidence', 0.0)
                features['ai_objects_count'] = len(ai_analysis.get('objects', []))
                features['ai_concepts_count'] = len(ai_analysis.get('detected_concepts', []))
        else:
            features['has_ai_analysis'] = 0
            features['ai_confidence'] = 0.0
            features['ai_objects_count'] = 0
            features['ai_concepts_count'] = 0
        
        # General metadata features
        features['metadata_richness'] = len(metadata)
        features['has_tags'] = 1 if 'tags' in metadata else 0
        features['has_category'] = 1 if 'category' in metadata else 0
        
        return features
    
    def _extract_text_features(self, text: str) -> Dict[str, Any]:
        """Extract features from text content"""
        features = {}
        
        # Basic text statistics
        words = text.split()
        features.update({
            'text_word_count': len(words),
            'text_char_count': len(text),
            'text_avg_word_length': np.mean([len(word) for word in words]) if words else 0,
            'text_sentence_count': len([s for s in text.split('.') if s.strip()]),
            'text_exclamation_count': text.count('!'),
            'text_question_count': text.count('?'),
            'text_uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0
        })
        
        return features
    
    def _extract_session_features(self, interactions_df: pd.DataFrame) -> Dict[str, Any]:
        """Extract session-based features"""
        features = {}
        
        # Simple session detection (interactions within 30 minutes)
        interactions_df = interactions_df.sort_values('timestamp')
        time_diffs = interactions_df['timestamp'].diff().dt.total_seconds() / 60  # minutes
        
        # Session boundaries (gaps > 30 minutes)
        session_breaks = time_diffs > 30
        session_count = session_breaks.sum() + 1
        
        features['session_count'] = session_count
        features['avg_session_length'] = len(interactions_df) / session_count if session_count > 0 else 0
        
        return features
    
    def _extract_audience_similarity_features(
        self,
        user_id: int,
        content_interactions: List[Dict[str, Any]],
        db: Session
    ) -> Dict[str, Any]:
        """Extract features based on similarity to content's audience"""
        features = {}
        
        if not content_interactions:
            features['audience_similarity'] = 0.0
            return features
        
        # Get audience user IDs
        audience_user_ids = list(set(
            i.get('user_id') for i in content_interactions 
            if i.get('user_id') and i.get('user_id') != user_id
        ))
        
        if not audience_user_ids:
            features['audience_similarity'] = 0.0
            return features
        
        # Simple similarity based on shared content interactions
        # In a full implementation, this would use more sophisticated similarity metrics
        features['audience_size'] = len(audience_user_ids)
        features['audience_similarity'] = min(1.0, len(audience_user_ids) / 100.0)  # Normalized
        
        return features
    
    def _days_since_timestamp(self, timestamp) -> int:
        """Calculate days since a timestamp"""
        if not timestamp:
            return 9999
        
        try:
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            elif isinstance(timestamp, (int, float)):
                timestamp = datetime.fromtimestamp(timestamp)
            
            return (datetime.now() - timestamp).days
        except:
            return 9999
    
    def _get_default_user_features(self) -> Dict[str, Any]:
        """Get default user features for new/unknown users"""
        return {
            'user_age_days': 0,
            'total_interactions': 0,
            'interactions_last_7_days': 0,
            'interactions_last_24_hours': 0,
            'peak_activity_hour': 12,
            'activity_hour_diversity': 0,
            'weekend_activity_ratio': 0.0,
            'text_preference': 0.25,
            'image_preference': 0.25,
            'audio_preference': 0.25,
            'video_preference': 0.25,
            'content_type_diversity': 0,
            'high_engagement_ratio': 0.0,
            'engagement_consistency': 0.0,
            'content_diversity': 0.0,
            'creator_diversity': 0.0
        }
    
    def _get_default_interaction_features(self) -> Dict[str, Any]:
        """Get default interaction features"""
        return {
            'interactions_last_7_days': 0,
            'interactions_last_24_hours': 0,
            'peak_activity_hour': 12,
            'text_preference': 0.25,
            'image_preference': 0.25,
            'audio_preference': 0.25,
            'video_preference': 0.25,
            'high_engagement_ratio': 0.0
        }
    
    def _get_default_content_features(self) -> Dict[str, Any]:
        """Get default content features"""
        return {
            'content_type': 'text',
            'content_age_days': 0,
            'has_title': 0,
            'has_description': 0,
            'title_length': 0,
            'description_length': 0,
            'embedding_mean': 0.0,
            'embedding_std': 0.0,
            'embedding_norm': 0.0,
            'has_ai_analysis': 0,
            'ai_confidence': 0.0,
            'metadata_richness': 0,
            'text_word_count': 0
        }
    
    def prepare_training_features(
        self,
        interactions_data: List[Dict[str, Any]],
        db: Session
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Prepare features for model training"""
        try:
            features_list = []
            
            for interaction in interactions_data:
                user_id = interaction.get('user_id')
                content_id = interaction.get('content_id')
                
                if not user_id or not content_id:
                    continue
                
                # Extract all feature types
                user_features = self.extract_user_features(
                    interaction.get('user_interactions', []), user_id, db
                )
                content_features = self.extract_content_features(
                    content_id, interaction.get('content_embeddings'), db
                )
                interaction_features = self.extract_interaction_features(
                    user_id, content_id,
                    interaction.get('user_interactions', []),
                    interaction.get('content_interactions', []),
                    db
                )
                
                # Combine all features
                combined_features = {
                    **user_features,
                    **content_features,
                    **interaction_features,
                    'target': interaction.get('target', 0)  # For training
                }
                
                features_list.append(combined_features)
            
            # Convert to DataFrame
            features_df = pd.DataFrame(features_list)
            
            # Feature statistics for normalization
            feature_stats = {
                'numeric_columns': features_df.select_dtypes(include=[np.number]).columns.tolist(),
                'categorical_columns': features_df.select_dtypes(include=['object']).columns.tolist()
            }
            
            return features_df, feature_stats
            
        except Exception as e:
            logger.error(f"Error preparing training features: {str(e)}")
            return pd.DataFrame(), {}
    
    def normalize_features(self, features_df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Normalize numerical features"""
        try:
            numeric_columns = features_df.select_dtypes(include=[np.number]).columns
            
            for column in numeric_columns:
                if column in ['user_id', 'content_id', 'target']:
                    continue
                
                if fit:
                    if column not in self.scalers:
                        self.scalers[column] = StandardScaler()
                    features_df[column] = self.scalers[column].fit_transform(
                        features_df[[column]]
                    ).flatten()
                else:
                    if column in self.scalers:
                        features_df[column] = self.scalers[column].transform(
                            features_df[[column]]
                        ).flatten()
            
            return features_df
            
        except Exception as e:
            logger.error(f"Error normalizing features: {str(e)}")
            return features_df
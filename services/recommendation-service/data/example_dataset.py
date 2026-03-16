"""
Example Dataset Generator for Two-Stage Recommendation System
Generates synthetic data for training and testing
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple
import logging
from sklearn.preprocessing import LabelEncoder
import random

logger = logging.getLogger(__name__)

class ExampleDatasetGenerator:
    """Generate synthetic recommendation dataset"""
    
    def __init__(self, seed: int = 42):
        np.random.seed(seed)
        random.seed(seed)
        
        # Dataset parameters
        self.num_users = 10000
        self.num_items = 5000
        self.num_categories = 20
        self.num_interactions = 100000
        
        # Content types
        self.content_types = ['video', 'article', 'podcast', 'image', 'document']
        self.categories = [f'category_{i}' for i in range(self.num_categories)]
        
        # Interaction types with weights
        self.interaction_types = {
            'view': 0.6,
            'like': 0.2,
            'share': 0.1,
            'comment': 0.05,
            'download': 0.05
        }
    
    def generate_complete_dataset(self, output_dir: str = "data/") -> Dict[str, str]:
        """Generate complete synthetic dataset"""
        
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info("Generating synthetic recommendation dataset...")
        
        # Generate base data
        users_df = self._generate_users()
        items_df = self._generate_items()
        interactions_df = self._generate_interactions(users_df, items_df)
        
        # Generate training features
        training_df = self._generate_training_features(users_df, items_df, interactions_df)
        
        # Save datasets
        file_paths = {}
        
        users_path = os.path.join(output_dir, "users.csv")
        users_df.to_csv(users_path, index=False)
        file_paths['users'] = users_path
        
        items_path = os.path.join(output_dir, "items.csv")
        items_df.to_csv(items_path, index=False)
        file_paths['items'] = items_path
        
        interactions_path = os.path.join(output_dir, "interactions.csv")
        interactions_df.to_csv(interactions_path, index=False)
        file_paths['interactions'] = interactions_path
        
        training_path = os.path.join(output_dir, "training_data.csv")
        training_df.to_csv(training_path, index=False)
        file_paths['training'] = training_path
        
        # Generate metadata
        metadata = self._generate_metadata(users_df, items_df, interactions_df, training_df)
        metadata_path = os.path.join(output_dir, "dataset_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)
        file_paths['metadata'] = metadata_path
        
        logger.info(f"Dataset generated successfully. Files saved to: {output_dir}")
        return file_paths
    
    def _generate_users(self) -> pd.DataFrame:
        """Generate synthetic user data"""
        
        logger.info("Generating user data...")
        
        users = []
        
        for user_id in range(1, self.num_users + 1):
            # User demographics
            age = np.random.normal(35, 12)
            age = max(18, min(80, int(age)))
            
            gender = np.random.choice(['M', 'F', 'O'], p=[0.45, 0.45, 0.1])
            
            # User behavior patterns
            activity_level = np.random.choice(['low', 'medium', 'high'], p=[0.3, 0.5, 0.2])
            
            # Signup date (last 2 years)
            signup_date = datetime.now() - timedelta(days=np.random.randint(1, 730))
            
            # Preferences (categories user is interested in)
            num_preferred_categories = np.random.poisson(3) + 1
            preferred_categories = np.random.choice(
                self.categories, 
                size=min(num_preferred_categories, len(self.categories)), 
                replace=False
            ).tolist()
            
            # Content type preferences
            content_type_prefs = {}
            for content_type in self.content_types:
                content_type_prefs[content_type] = np.random.beta(2, 2)
            
            user = {
                'user_id': user_id,
                'age': age,
                'gender': gender,
                'activity_level': activity_level,
                'signup_date': signup_date,
                'preferred_categories': json.dumps(preferred_categories),
                'content_type_preferences': json.dumps(content_type_prefs),
                'location_country': np.random.choice(['US', 'UK', 'CA', 'AU', 'DE', 'FR', 'JP'], 
                                                   p=[0.4, 0.15, 0.1, 0.05, 0.1, 0.1, 0.1]),
                'premium_user': np.random.choice([True, False], p=[0.2, 0.8])
            }
            
            users.append(user)
        
        return pd.DataFrame(users)
    
    def _generate_items(self) -> pd.DataFrame:
        """Generate synthetic item/content data"""
        
        logger.info("Generating item data...")
        
        items = []
        
        for item_id in range(1, self.num_items + 1):
            # Basic item properties
            content_type = np.random.choice(self.content_types)
            category = np.random.choice(self.categories)
            
            # Content metadata
            title_length = np.random.poisson(8) + 3
            description_length = np.random.poisson(50) + 10
            
            # Quality metrics
            quality_score = np.random.beta(3, 2)  # Skewed towards higher quality
            
            # Popularity metrics
            view_count = np.random.pareto(1) * 1000
            like_count = int(view_count * np.random.beta(1, 10))
            share_count = int(like_count * np.random.beta(1, 5))
            
            # Temporal features
            publish_date = datetime.now() - timedelta(days=np.random.randint(1, 1095))  # Last 3 years
            
            # Content-specific features
            if content_type == 'video':
                duration = np.random.lognormal(5, 1)  # Video duration in seconds
                resolution = np.random.choice(['720p', '1080p', '4K'], p=[0.3, 0.6, 0.1])
            elif content_type == 'article':
                duration = np.random.poisson(300) + 60  # Reading time in seconds
                resolution = None
            elif content_type == 'podcast':
                duration = np.random.normal(1800, 600)  # Podcast length
                resolution = None
            else:
                duration = None
                resolution = None
            
            # Language and region
            language = np.random.choice(['en', 'es', 'fr', 'de', 'ja'], p=[0.6, 0.15, 0.1, 0.1, 0.05])
            
            # Tags (for content-based filtering)
            num_tags = np.random.poisson(3) + 1
            all_tags = [f'tag_{i}' for i in range(100)]
            tags = np.random.choice(all_tags, size=min(num_tags, len(all_tags)), replace=False).tolist()
            
            item = {
                'item_id': item_id,
                'content_type': content_type,
                'category': category,
                'title_length': title_length,
                'description_length': description_length,
                'quality_score': quality_score,
                'view_count': int(view_count),
                'like_count': like_count,
                'share_count': share_count,
                'publish_date': publish_date,
                'duration': duration,
                'resolution': resolution,
                'language': language,
                'tags': json.dumps(tags),
                'is_premium': np.random.choice([True, False], p=[0.3, 0.7])
            }
            
            items.append(item)
        
        return pd.DataFrame(items)
    
    def _generate_interactions(self, users_df: pd.DataFrame, items_df: pd.DataFrame) -> pd.DataFrame:
        """Generate synthetic user-item interactions"""
        
        logger.info("Generating interaction data...")
        
        interactions = []
        
        # Create user preference profiles
        user_profiles = self._create_user_profiles(users_df, items_df)
        
        for _ in range(self.num_interactions):
            # Select user (power law distribution - some users are more active)
            user_weights = np.power(np.arange(1, len(users_df) + 1), -0.8)
            user_weights = user_weights / user_weights.sum()
            user_idx = np.random.choice(len(users_df), p=user_weights)
            user_id = users_df.iloc[user_idx]['user_id']
            
            # Select item based on user preferences
            item_id = self._select_item_for_user(user_id, user_profiles, items_df)
            
            # Generate interaction type
            interaction_type = np.random.choice(
                list(self.interaction_types.keys()),
                p=list(self.interaction_types.values())
            )
            
            # Generate timestamp (last 6 months, with recent bias)
            days_ago = np.random.exponential(30)
            days_ago = min(days_ago, 180)
            timestamp = datetime.now() - timedelta(days=days_ago)
            
            # Generate rating (if applicable)
            rating = None
            if interaction_type in ['like', 'comment'] and np.random.random() < 0.3:
                rating = np.random.choice([3, 4, 5], p=[0.2, 0.3, 0.5])
            
            # Generate session info
            session_id = f"session_{np.random.randint(1, 1000000)}"
            
            # Generate duration (for views)
            duration = None
            if interaction_type == 'view':
                item_duration = items_df[items_df['item_id'] == item_id]['duration'].iloc[0]
                if item_duration:
                    # User watches some fraction of content
                    watch_fraction = np.random.beta(2, 3)
                    duration = item_duration * watch_fraction
            
            interaction = {
                'user_id': user_id,
                'item_id': item_id,
                'interaction_type': interaction_type,
                'timestamp': timestamp,
                'rating': rating,
                'session_id': session_id,
                'duration': duration,
                'device_type': np.random.choice(['mobile', 'desktop', 'tablet'], p=[0.6, 0.3, 0.1]),
                'platform': np.random.choice(['web', 'ios', 'android'], p=[0.4, 0.3, 0.3])
            }
            
            interactions.append(interaction)
        
        return pd.DataFrame(interactions)
    
    def _create_user_profiles(self, users_df: pd.DataFrame, items_df: pd.DataFrame) -> Dict[int, Dict[str, float]]:
        """Create user preference profiles"""
        
        user_profiles = {}
        
        for _, user in users_df.iterrows():
            user_id = user['user_id']
            
            # Parse preferences
            preferred_categories = json.loads(user['preferred_categories'])
            content_type_prefs = json.loads(user['content_type_preferences'])
            
            # Create preference weights
            category_weights = {}
            for category in self.categories:
                if category in preferred_categories:
                    category_weights[category] = np.random.beta(3, 1)
                else:
                    category_weights[category] = np.random.beta(1, 3)
            
            user_profiles[user_id] = {
                'category_weights': category_weights,
                'content_type_weights': content_type_prefs,
                'quality_threshold': np.random.beta(2, 3),
                'recency_preference': np.random.beta(2, 2)
            }
        
        return user_profiles
    
    def _select_item_for_user(self, user_id: int, user_profiles: Dict, items_df: pd.DataFrame) -> int:
        """Select an item for a user based on preferences"""
        
        profile = user_profiles[user_id]
        
        # Calculate item scores for this user
        item_scores = []
        
        for _, item in items_df.iterrows():
            score = 0.0
            
            # Category preference
            category_weight = profile['category_weights'].get(item['category'], 0.1)
            score += category_weight * 0.4
            
            # Content type preference
            content_type_weight = profile['content_type_weights'].get(item['content_type'], 0.1)
            score += content_type_weight * 0.3
            
            # Quality preference
            if item['quality_score'] >= profile['quality_threshold']:
                score += 0.2
            
            # Recency preference
            days_since_publish = (datetime.now() - item['publish_date']).days
            recency_score = np.exp(-days_since_publish / 365) * profile['recency_preference']
            score += recency_score * 0.1
            
            # Add some randomness
            score += np.random.normal(0, 0.1)
            
            item_scores.append(score)
        
        # Select item based on scores (softmax selection)
        item_scores = np.array(item_scores)
        item_scores = np.exp(item_scores * 3)  # Temperature scaling
        item_probs = item_scores / item_scores.sum()
        
        selected_idx = np.random.choice(len(items_df), p=item_probs)
        return items_df.iloc[selected_idx]['item_id']
    
    def _generate_training_features(
        self, 
        users_df: pd.DataFrame, 
        items_df: pd.DataFrame, 
        interactions_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Generate training dataset with features"""
        
        logger.info("Generating training features...")
        
        training_data = []
        
        # Create positive samples from interactions
        for _, interaction in interactions_df.iterrows():
            user_id = interaction['user_id']
            item_id = interaction['item_id']
            
            # Get user and item data
            user_data = users_df[users_df['user_id'] == user_id].iloc[0]
            item_data = items_df[items_df['item_id'] == item_id].iloc[0]
            
            # Extract features
            features = self._extract_training_features(user_data, item_data, interaction, interactions_df)
            
            # Label (positive interaction)
            label = self._get_interaction_label(interaction)
            
            features['label'] = label
            training_data.append(features)
        
        # Generate negative samples
        negative_samples = self._generate_negative_training_samples(
            users_df, items_df, interactions_df, len(training_data)
        )
        training_data.extend(negative_samples)
        
        return pd.DataFrame(training_data)
    
    def _extract_training_features(
        self, 
        user_data: pd.Series, 
        item_data: pd.Series, 
        interaction: pd.Series,
        interactions_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Extract features for training"""
        
        # User features
        user_features = {
            'user_age': user_data['age'],
            'user_gender': 1 if user_data['gender'] == 'M' else (2 if user_data['gender'] == 'F' else 0),
            'user_activity_level': {'low': 0, 'medium': 1, 'high': 2}[user_data['activity_level']],
            'user_premium': int(user_data['premium_user']),
            'user_days_since_signup': (datetime.now() - user_data['signup_date']).days
        }
        
        # Item features
        item_features = {
            'content_type': self.content_types.index(item_data['content_type']),
            'content_category': self.categories.index(item_data['category']),
            'content_quality': item_data['quality_score'],
            'content_popularity': np.log1p(item_data['view_count']),
            'content_recency': (datetime.now() - item_data['publish_date']).days,
            'content_duration': item_data['duration'] if pd.notna(item_data['duration']) else 0,
            'content_premium': int(item_data['is_premium'])
        }
        
        # Interaction context features
        context_features = {
            'time_of_day': interaction['timestamp'].hour,
            'day_of_week': interaction['timestamp'].weekday(),
            'device_type': ['mobile', 'desktop', 'tablet'].index(interaction['device_type']),
            'platform': ['web', 'ios', 'android'].index(interaction['platform'])
        }
        
        # User-item interaction features
        user_item_features = self._extract_user_item_features(
            user_data['user_id'], item_data['item_id'], interactions_df
        )
        
        # Combine all features
        all_features = {
            **user_features,
            **item_features,
            **context_features,
            **user_item_features
        }
        
        return all_features
    
    def _extract_user_item_features(self, user_id: int, item_id: int, interactions_df: pd.DataFrame) -> Dict[str, float]:
        """Extract user-item specific features"""
        
        # User's historical interactions
        user_interactions = interactions_df[interactions_df['user_id'] == user_id]
        
        # Item's interaction history
        item_interactions = interactions_df[interactions_df['item_id'] == item_id]
        
        return {
            'user_total_interactions': len(user_interactions),
            'user_avg_rating': user_interactions['rating'].mean() if len(user_interactions) > 0 else 0,
            'item_total_interactions': len(item_interactions),
            'item_avg_rating': item_interactions['rating'].mean() if len(item_interactions) > 0 else 0,
            'user_item_similarity': np.random.beta(2, 5),  # Simplified similarity
            'collaborative_score': np.random.beta(2, 5),   # Simplified CF score
            'content_based_score': np.random.beta(2, 5)    # Simplified CB score
        }
    
    def _get_interaction_label(self, interaction: pd.Series) -> float:
        """Convert interaction to training label"""
        
        interaction_type = interaction['interaction_type']
        rating = interaction.get('rating')
        duration = interaction.get('duration')
        
        # Define positive interaction criteria
        if interaction_type in ['like', 'share', 'comment']:
            return 1.0
        elif interaction_type == 'view':
            # Consider long views as positive
            if duration and duration > 180:  # 3 minutes
                return 1.0
            else:
                return 0.5  # Neutral
        elif rating and rating >= 4:
            return 1.0
        else:
            return 0.0
    
    def _generate_negative_training_samples(
        self, 
        users_df: pd.DataFrame, 
        items_df: pd.DataFrame, 
        interactions_df: pd.DataFrame,
        num_positive_samples: int
    ) -> List[Dict[str, Any]]:
        """Generate negative training samples"""
        
        negative_samples = []
        num_negative_samples = num_positive_samples // 2  # 1:2 positive to negative ratio
        
        # Create user-item interaction matrix
        user_items = interactions_df.groupby('user_id')['item_id'].apply(set).to_dict()
        
        for _ in range(num_negative_samples):
            # Select random user and item
            user_id = np.random.choice(users_df['user_id'])
            item_id = np.random.choice(items_df['item_id'])
            
            # Ensure this is a negative sample (user hasn't interacted with item)
            if user_id in user_items and item_id in user_items[user_id]:
                continue
            
            # Get user and item data
            user_data = users_df[users_df['user_id'] == user_id].iloc[0]
            item_data = items_df[items_df['item_id'] == item_id].iloc[0]
            
            # Create fake interaction for feature extraction
            fake_interaction = pd.Series({
                'user_id': user_id,
                'item_id': item_id,
                'interaction_type': 'negative',
                'timestamp': datetime.now(),
                'rating': None,
                'duration': None,
                'device_type': np.random.choice(['mobile', 'desktop', 'tablet']),
                'platform': np.random.choice(['web', 'ios', 'android'])
            })
            
            # Extract features
            features = self._extract_training_features(user_data, item_data, fake_interaction, interactions_df)
            features['label'] = 0.0  # Negative label
            
            negative_samples.append(features)
        
        return negative_samples
    
    def _generate_metadata(
        self, 
        users_df: pd.DataFrame, 
        items_df: pd.DataFrame, 
        interactions_df: pd.DataFrame,
        training_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Generate dataset metadata"""
        
        return {
            'dataset_info': {
                'generated_at': datetime.now().isoformat(),
                'num_users': len(users_df),
                'num_items': len(items_df),
                'num_interactions': len(interactions_df),
                'num_training_samples': len(training_df),
                'content_types': self.content_types,
                'categories': self.categories,
                'interaction_types': list(self.interaction_types.keys())
            },
            'statistics': {
                'avg_interactions_per_user': interactions_df.groupby('user_id').size().mean(),
                'avg_interactions_per_item': interactions_df.groupby('item_id').size().mean(),
                'interaction_type_distribution': interactions_df['interaction_type'].value_counts().to_dict(),
                'content_type_distribution': items_df['content_type'].value_counts().to_dict(),
                'positive_label_ratio': (training_df['label'] > 0.5).mean()
            },
            'data_quality': {
                'missing_ratings_ratio': interactions_df['rating'].isna().mean(),
                'missing_duration_ratio': interactions_df['duration'].isna().mean(),
                'unique_users_ratio': len(interactions_df['user_id'].unique()) / len(users_df),
                'unique_items_ratio': len(interactions_df['item_id'].unique()) / len(items_df)
            }
        }


# CLI interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate synthetic recommendation dataset')
    parser.add_argument('--output-dir', default='data/', help='Output directory')
    parser.add_argument('--num-users', type=int, default=10000, help='Number of users')
    parser.add_argument('--num-items', type=int, default=5000, help='Number of items')
    parser.add_argument('--num-interactions', type=int, default=100000, help='Number of interactions')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Generate dataset
    generator = ExampleDatasetGenerator(seed=args.seed)
    generator.num_users = args.num_users
    generator.num_items = args.num_items
    generator.num_interactions = args.num_interactions
    
    file_paths = generator.generate_complete_dataset(args.output_dir)
    
    print("Dataset generated successfully!")
    print("Generated files:")
    for name, path in file_paths.items():
        print(f"  {name}: {path}")
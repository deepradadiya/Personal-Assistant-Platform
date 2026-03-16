"""
Complete Example: Two-Stage Recommendation System
Demonstrates the full workflow from data generation to inference
"""

import asyncio
import pandas as pd
import numpy as np
import logging
import os
import sys
from datetime import datetime, timedelta
import json

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data.example_dataset import ExampleDatasetGenerator
from training.training_pipeline import TrainingPipeline
from engines.two_stage_recommender import TwoStageRecommender
from api.inference_api import app
import uvicorn

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RecommendationSystemDemo:
    """Complete demonstration of the two-stage recommendation system"""
    
    def __init__(self, base_dir: str = "demo_output/"):
        self.base_dir = base_dir
        self.data_dir = os.path.join(base_dir, "data")
        self.model_dir = os.path.join(base_dir, "models")
        self.config_dir = os.path.join(base_dir, "config")
        
        # Create directories
        for dir_path in [self.data_dir, self.model_dir, self.config_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Initialize components
        self.dataset_generator = ExampleDatasetGenerator(seed=42)
        self.training_pipeline = TrainingPipeline(
            model_save_path=self.model_dir,
            data_path=self.data_dir,
            config_path=os.path.join(self.config_dir, "training_config.json")
        )
        self.recommender = TwoStageRecommender(
            model_save_path=self.model_dir,
            candidate_pool_size=100,
            final_recommendations=10
        )
    
    async def run_complete_demo(self):
        """Run the complete demonstration"""
        
        logger.info("Starting complete recommendation system demo...")
        
        try:
            # Step 1: Generate synthetic dataset
            logger.info("Step 1: Generating synthetic dataset...")
            dataset_files = await self._generate_dataset()
            
            # Step 2: Load and explore data
            logger.info("Step 2: Loading and exploring data...")
            data_stats = await self._explore_dataset(dataset_files)
            
            # Step 3: Train models
            logger.info("Step 3: Training recommendation models...")
            training_results = await self._train_models(dataset_files)
            
            # Step 4: Evaluate models
            logger.info("Step 4: Evaluating models...")
            evaluation_results = await self._evaluate_models(dataset_files)
            
            # Step 5: Generate sample recommendations
            logger.info("Step 5: Generating sample recommendations...")
            recommendation_examples = await self._generate_sample_recommendations(dataset_files)
            
            # Step 6: Create demo report
            logger.info("Step 6: Creating demo report...")
            demo_report = self._create_demo_report(
                data_stats, training_results, evaluation_results, recommendation_examples
            )
            
            # Save demo report
            report_path = os.path.join(self.base_dir, "demo_report.json")
            with open(report_path, 'w') as f:
                json.dump(demo_report, f, indent=2, default=str)
            
            logger.info(f"Demo completed successfully! Report saved to: {report_path}")
            return demo_report
            
        except Exception as e:
            logger.error(f"Error in demo: {str(e)}")
            raise
    
    async def _generate_dataset(self) -> dict:
        """Generate synthetic dataset"""
        
        # Configure dataset size for demo
        self.dataset_generator.num_users = 1000
        self.dataset_generator.num_items = 500
        self.dataset_generator.num_interactions = 10000
        
        # Generate dataset
        dataset_files = self.dataset_generator.generate_complete_dataset(self.data_dir)
        
        logger.info(f"Generated dataset with files: {list(dataset_files.keys())}")
        return dataset_files
    
    async def _explore_dataset(self, dataset_files: dict) -> dict:
        """Explore the generated dataset"""
        
        # Load datasets
        users_df = pd.read_csv(dataset_files['users'])
        items_df = pd.read_csv(dataset_files['items'])
        interactions_df = pd.read_csv(dataset_files['interactions'])
        training_df = pd.read_csv(dataset_files['training'])
        
        # Calculate statistics
        stats = {
            'users': {
                'total_count': len(users_df),
                'age_distribution': {
                    'mean': users_df['age'].mean(),
                    'std': users_df['age'].std(),
                    'min': users_df['age'].min(),
                    'max': users_df['age'].max()
                },
                'gender_distribution': users_df['gender'].value_counts().to_dict(),
                'activity_distribution': users_df['activity_level'].value_counts().to_dict(),
                'premium_ratio': users_df['premium_user'].mean()
            },
            'items': {
                'total_count': len(items_df),
                'content_type_distribution': items_df['content_type'].value_counts().to_dict(),
                'category_distribution': items_df['category'].value_counts().head(10).to_dict(),
                'quality_stats': {
                    'mean': items_df['quality_score'].mean(),
                    'std': items_df['quality_score'].std()
                },
                'premium_ratio': items_df['is_premium'].mean()
            },
            'interactions': {
                'total_count': len(interactions_df),
                'interaction_type_distribution': interactions_df['interaction_type'].value_counts().to_dict(),
                'unique_users': interactions_df['user_id'].nunique(),
                'unique_items': interactions_df['item_id'].nunique(),
                'avg_interactions_per_user': interactions_df.groupby('user_id').size().mean(),
                'avg_interactions_per_item': interactions_df.groupby('item_id').size().mean()
            },
            'training': {
                'total_samples': len(training_df),
                'positive_ratio': (training_df['label'] > 0.5).mean(),
                'feature_count': len(training_df.columns) - 1  # Exclude label column
            }
        }
        
        return stats
    
    async def _train_models(self, dataset_files: dict) -> dict:
        """Train the recommendation models"""
        
        # Load training data
        training_df = pd.read_csv(dataset_files['training'])
        
        # Split into train/validation/test
        from sklearn.model_selection import train_test_split
        
        train_data, temp_data = train_test_split(
            training_df, test_size=0.3, random_state=42, stratify=training_df['label']
        )
        val_data, test_data = train_test_split(
            temp_data, test_size=0.5, random_state=42, stratify=temp_data['label']
        )
        
        # Train models with smaller parameters for demo
        training_results = await self.recommender.train_models(
            training_data=train_data,
            validation_data=val_data,
            epochs=20,  # Reduced for demo
            batch_size=256,
            learning_rate=0.001
        )
        
        return training_results
    
    async def _evaluate_models(self, dataset_files: dict) -> dict:
        """Evaluate the trained models"""
        
        # Load test data
        training_df = pd.read_csv(dataset_files['training'])
        
        # Use a subset for evaluation
        test_data = training_df.sample(n=min(1000, len(training_df)), random_state=42)
        
        # Evaluate models
        evaluation_results = await self.recommender.evaluate_model(test_data)
        
        return evaluation_results
    
    async def _generate_sample_recommendations(self, dataset_files: dict) -> dict:
        """Generate sample recommendations for demo users"""
        
        # Load data
        users_df = pd.read_csv(dataset_files['users'])
        interactions_df = pd.read_csv(dataset_files['interactions'])
        
        # Select sample users
        sample_users = users_df.sample(n=5, random_state=42)
        
        recommendation_examples = {}
        
        for _, user in sample_users.iterrows():
            user_id = user['user_id']
            
            # Get user interactions
            user_interactions = interactions_df[
                interactions_df['user_id'] == user_id
            ].to_dict('records')
            
            # Convert timestamp strings to datetime objects
            for interaction in user_interactions:
                if isinstance(interaction['timestamp'], str):
                    interaction['timestamp'] = pd.to_datetime(interaction['timestamp'])
            
            try:
                # Generate recommendations (mock database session)
                recommendations = await self.recommender.recommend(
                    user_id=user_id,
                    user_interactions=user_interactions,
                    content_type_filter=None,
                    db=None  # Mock session for demo
                )
                
                recommendation_examples[f"user_{user_id}"] = {
                    'user_profile': {
                        'age': user['age'],
                        'gender': user['gender'],
                        'activity_level': user['activity_level'],
                        'premium_user': user['premium_user']
                    },
                    'interaction_history': {
                        'total_interactions': len(user_interactions),
                        'interaction_types': pd.Series([i['interaction_type'] for i in user_interactions]).value_counts().to_dict()
                    },
                    'recommendations': recommendations[:5],  # Top 5 recommendations
                    'recommendation_count': len(recommendations)
                }
                
            except Exception as e:
                logger.warning(f"Could not generate recommendations for user {user_id}: {str(e)}")
                recommendation_examples[f"user_{user_id}"] = {
                    'error': str(e),
                    'user_profile': {
                        'age': user['age'],
                        'gender': user['gender'],
                        'activity_level': user['activity_level']
                    }
                }
        
        return recommendation_examples
    
    def _create_demo_report(
        self, 
        data_stats: dict, 
        training_results: dict, 
        evaluation_results: dict, 
        recommendation_examples: dict
    ) -> dict:
        """Create comprehensive demo report"""
        
        return {
            'demo_info': {
                'generated_at': datetime.now().isoformat(),
                'demo_version': '1.0.0',
                'system_type': 'two_stage_neural_recommendation'
            },
            'dataset_statistics': data_stats,
            'training_results': training_results,
            'evaluation_results': evaluation_results,
            'recommendation_examples': recommendation_examples,
            'system_architecture': {
                'stage_1': 'Candidate Generation (Two-Tower Neural Network + Collaborative Filtering)',
                'stage_2': 'Ranking (Deep Neural Network)',
                'features': [
                    'User demographics and behavior',
                    'Content metadata and popularity',
                    'Interaction context and history',
                    'Collaborative filtering signals',
                    'Content-based similarity'
                ],
                'models': [
                    'Two-Tower Neural Network for embedding similarity',
                    'Deep Neural Network for ranking',
                    'Collaborative Filtering for candidate generation',
                    'Content-Based Filtering for preferences'
                ]
            },
            'performance_summary': {
                'candidate_generation': 'Embedding-based similarity with collaborative filtering',
                'ranking_accuracy': 'Deep neural network with multiple feature types',
                'scalability': 'Designed for real-time inference with batch training',
                'personalization': 'Multi-strategy approach for diverse user preferences'
            }
        }
    
    def start_api_server(self, port: int = 8006):
        """Start the inference API server"""
        
        logger.info(f"Starting recommendation API server on port {port}...")
        uvicorn.run(app, host="0.0.0.0", port=port)


# Example usage functions
async def quick_demo():
    """Run a quick demonstration"""
    
    demo = RecommendationSystemDemo("quick_demo_output/")
    
    # Configure for quick demo
    demo.dataset_generator.num_users = 100
    demo.dataset_generator.num_items = 50
    demo.dataset_generator.num_interactions = 1000
    
    results = await demo.run_complete_demo()
    
    print("\n" + "="*50)
    print("QUICK DEMO RESULTS")
    print("="*50)
    
    print(f"\nDataset Statistics:")
    print(f"  Users: {results['dataset_statistics']['users']['total_count']}")
    print(f"  Items: {results['dataset_statistics']['items']['total_count']}")
    print(f"  Interactions: {results['dataset_statistics']['interactions']['total_count']}")
    print(f"  Training Samples: {results['dataset_statistics']['training']['total_samples']}")
    
    print(f"\nTraining Results:")
    if 'two_tower_metrics' in results['training_results']:
        print(f"  Two-Tower Best Val Loss: {results['training_results']['two_tower_metrics']['best_val_loss']:.4f}")
    if 'ranking_metrics' in results['training_results']:
        print(f"  Ranking Best Val Loss: {results['training_results']['ranking_metrics']['best_val_loss']:.4f}")
    
    print(f"\nSample Recommendations Generated: {len(results['recommendation_examples'])}")
    
    return results

async def full_demo():
    """Run a full demonstration with larger dataset"""
    
    demo = RecommendationSystemDemo("full_demo_output/")
    results = await demo.run_complete_demo()
    
    print("\n" + "="*50)
    print("FULL DEMO COMPLETED")
    print("="*50)
    print(f"Results saved to: full_demo_output/demo_report.json")
    
    return results

def api_demo():
    """Start the API server for interactive testing"""
    
    demo = RecommendationSystemDemo("api_demo_output/")
    
    print("\n" + "="*50)
    print("STARTING API DEMO")
    print("="*50)
    print("API will be available at: http://localhost:8006")
    print("API Documentation: http://localhost:8006/docs")
    print("Health Check: http://localhost:8006/health")
    print("\nPress Ctrl+C to stop the server")
    
    demo.start_api_server(port=8006)

# CLI interface
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Two-Stage Recommendation System Demo')
    parser.add_argument(
        '--mode', 
        choices=['quick', 'full', 'api'], 
        default='quick',
        help='Demo mode: quick (small dataset), full (large dataset), or api (start server)'
    )
    
    args = parser.parse_args()
    
    if args.mode == 'quick':
        print("Running quick demo with small dataset...")
        asyncio.run(quick_demo())
    elif args.mode == 'full':
        print("Running full demo with large dataset...")
        asyncio.run(full_demo())
    elif args.mode == 'api':
        print("Starting API server...")
        api_demo()
    
    print("\nDemo completed!")
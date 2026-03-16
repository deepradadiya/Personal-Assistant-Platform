import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import mlflow
import mlflow.pytorch
import torch
import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from shared.models import UserInteraction, Content, User
from services.recommendation_service.models.collaborative_filtering import CollaborativeFilteringModel
from services.recommendation_service.models.content_based import ContentBasedModel
from services.recommendation_service.models.hybrid_model import HybridRecommendationModel
import argparse
from datetime import datetime
import json

class RecommendationTrainingPipeline:
    def __init__(self, database_url: str, mlflow_tracking_uri: str):
        self.database_url = database_url
        self.engine = create_engine(database_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Set MLflow tracking
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment("recommendation-models")
        
    def run_training(self, config: dict):
        """Run the complete training pipeline"""
        
        with mlflow.start_run(run_name=f"recommendation_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            
            # Log configuration
            mlflow.log_params(config)
            
            db = self.SessionLocal()
            
            try:
                # Initialize models
                cf_model = CollaborativeFilteringModel(
                    embedding_dim=config.get('embedding_dim', 50)
                )
                content_model = ContentBasedModel(
                    max_features=config.get('max_features', 5000),
                    n_components=config.get('n_components', 100)
                )
                hybrid_model = HybridRecommendationModel(cf_model, content_model)
                
                # Train collaborative filtering model
                print("Training collaborative filtering model...")
                cf_metrics = await cf_model.train(
                    db, 
                    epochs=config.get('cf_epochs', 100),
                    lr=config.get('cf_learning_rate', 0.01)
                )
                
                # Log CF metrics
                for key, value in cf_metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"cf_{key}", value)
                
                # Train content-based model
                print("Training content-based model...")
                content_metrics = await content_model.train(db)
                
                # Log content metrics
                for key, value in content_metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"content_{key}", value)
                
                # Update hybrid model weights
                await hybrid_model.update_weights(cf_metrics, content_metrics)
                
                # Evaluate hybrid model
                print("Evaluating hybrid model...")
                evaluation_metrics = await self._evaluate_hybrid_model(hybrid_model, db, config)
                
                # Log evaluation metrics
                for key, value in evaluation_metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(f"hybrid_{key}", value)
                
                # Save models
                self._save_models(cf_model, content_model, hybrid_model, config)
                
                # Log model artifacts
                mlflow.log_artifact("cf_model.pkl")
                mlflow.log_artifact("content_model.pkl")
                mlflow.log_artifact("hybrid_model.pkl")
                
                print("Training completed successfully!")
                
                return {
                    "status": "success",
                    "cf_metrics": cf_metrics,
                    "content_metrics": content_metrics,
                    "evaluation_metrics": evaluation_metrics
                }
                
            except Exception as e:
                print(f"Training failed: {e}")
                mlflow.log_param("error", str(e))
                return {"status": "failed", "error": str(e)}
                
            finally:
                db.close()
    
    async def _evaluate_hybrid_model(self, hybrid_model, db, config):
        """Evaluate the hybrid recommendation model"""
        
        # Get test users (users with sufficient interactions)
        test_users = db.query(User.id).join(UserInteraction).group_by(User.id).having(
            func.count(UserInteraction.id) >= 5
        ).limit(100).all()
        
        if not test_users:
            return {"error": "No test users available"}
        
        total_precision = 0
        total_recall = 0
        total_ndcg = 0
        evaluated_users = 0
        
        for user_tuple in test_users:
            user_id = user_tuple[0]
            
            try:
                # Get user's interactions
                user_interactions = db.query(UserInteraction).filter(
                    UserInteraction.user_id == user_id
                ).all()
                
                # Split into train/test (80/20)
                split_idx = int(len(user_interactions) * 0.8)
                test_interactions = user_interactions[split_idx:]
                
                if len(test_interactions) < 2:
                    continue
                
                # Get recommendations
                recommendations = await hybrid_model.recommend(
                    user_id=user_id,
                    limit=10,
                    db=db
                )
                
                if not recommendations:
                    continue
                
                # Calculate metrics
                recommended_ids = set(r['content_id'] for r in recommendations)
                actual_ids = set(i.content_id for i in test_interactions if i.rating and i.rating >= 4.0)
                
                if actual_ids:
                    # Precision@10
                    precision = len(recommended_ids.intersection(actual_ids)) / len(recommended_ids)
                    
                    # Recall@10
                    recall = len(recommended_ids.intersection(actual_ids)) / len(actual_ids)
                    
                    # Simple NDCG approximation
                    ndcg = self._calculate_simple_ndcg(recommendations, actual_ids)
                    
                    total_precision += precision
                    total_recall += recall
                    total_ndcg += ndcg
                    evaluated_users += 1
                    
            except Exception as e:
                print(f"Error evaluating user {user_id}: {e}")
                continue
        
        if evaluated_users == 0:
            return {"error": "No users could be evaluated"}
        
        return {
            "precision_at_10": total_precision / evaluated_users,
            "recall_at_10": total_recall / evaluated_users,
            "ndcg_at_10": total_ndcg / evaluated_users,
            "evaluated_users": evaluated_users
        }
    
    def _calculate_simple_ndcg(self, recommendations, relevant_ids):
        """Calculate a simple NDCG score"""
        
        dcg = 0
        idcg = 0
        
        for i, rec in enumerate(recommendations):
            relevance = 1 if rec['content_id'] in relevant_ids else 0
            dcg += relevance / np.log2(i + 2)
        
        # Ideal DCG (assuming all relevant items are at the top)
        for i in range(min(len(relevant_ids), len(recommendations))):
            idcg += 1 / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0
    
    def _save_models(self, cf_model, content_model, hybrid_model, config):
        """Save trained models"""
        
        import pickle
        
        # Save collaborative filtering model
        with open("cf_model.pkl", "wb") as f:
            pickle.dump({
                'model': cf_model.model.state_dict() if cf_model.model else None,
                'user_to_idx': cf_model.user_to_idx,
                'item_to_idx': cf_model.item_to_idx,
                'idx_to_user': cf_model.idx_to_user,
                'idx_to_item': cf_model.idx_to_item,
                'embedding_dim': cf_model.embedding_dim,
                'metrics': cf_model.metrics
            }, f)
        
        # Save content-based model
        with open("content_model.pkl", "wb") as f:
            pickle.dump({
                'tfidf_vectorizer': content_model.tfidf_vectorizer,
                'svd': content_model.svd,
                'content_features': content_model.content_features,
                'content_ids': content_model.content_ids,
                'user_profiles': content_model.user_profiles,
                'metrics': content_model.metrics
            }, f)
        
        # Save hybrid model configuration
        with open("hybrid_model.pkl", "wb") as f:
            pickle.dump({
                'cf_weight': hybrid_model.cf_weight,
                'content_weight': hybrid_model.content_weight,
                'metrics': hybrid_model.metrics,
                'config': config
            }, f)

def main():
    parser = argparse.ArgumentParser(description="Train recommendation models")
    parser.add_argument("--database-url", default="postgresql://admin:password@localhost:5432/ai_platform")
    parser.add_argument("--mlflow-uri", default="http://localhost:5000")
    parser.add_argument("--embedding-dim", type=int, default=50)
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--n-components", type=int, default=100)
    parser.add_argument("--cf-epochs", type=int, default=100)
    parser.add_argument("--cf-learning-rate", type=float, default=0.01)
    
    args = parser.parse_args()
    
    config = {
        'embedding_dim': args.embedding_dim,
        'max_features': args.max_features,
        'n_components': args.n_components,
        'cf_epochs': args.cf_epochs,
        'cf_learning_rate': args.cf_learning_rate,
        'training_date': datetime.now().isoformat()
    }
    
    pipeline = RecommendationTrainingPipeline(args.database_url, args.mlflow_uri)
    result = pipeline.run_training(config)
    
    print(f"Training result: {result}")

if __name__ == "__main__":
    import asyncio
    
    # Add async support
    import sys
    if sys.version_info >= (3, 7):
        asyncio.run(main())
    else:
        loop = asyncio.get_event_loop()
        loop.run_until_complete(main())

# Add missing import
from sqlalchemy import func
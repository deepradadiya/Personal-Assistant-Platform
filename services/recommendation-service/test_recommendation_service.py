#!/usr/bin/env python3
"""
Comprehensive test suite for the Recommendation Service
Tests all models and real-time capabilities
"""

import asyncio
import sys
import os
import time
import json
import numpy as np
from typing import List, Dict, Any
import tempfile
import shutil

# Add the service directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.collaborative_filtering import CollaborativeFilteringModel
from models.content_based import ContentBasedModel
from models.hybrid_model import HybridRecommendationModel
from models.advanced_recommender import AdvancedRecommendationEngine
from models.real_time_recommender import RealTimeRecommendationEngine, UserEvent
from models.deep_learning_models import NeuralCollaborativeFiltering, DeepFM, VariationalAutoEncoder

# Mock database and Redis for testing
class MockDB:
    def __init__(self):
        self.users = []
        self.content = []
        self.interactions = []
        
    def query(self, model_class):
        if model_class.__name__ == 'User':
            return MockQuery(self.users)
        elif model_class.__name__ == 'Content':
            return MockQuery(self.content)
        elif model_class.__name__ == 'UserInteraction':
            return MockQuery(self.interactions)
        return MockQuery([])

class MockQuery:
    def __init__(self, data):
        self.data = data
        
    def all(self):
        return self.data
    
    def filter(self, *args):
        return self
    
    def limit(self, n):
        return MockQuery(self.data[:n])
    
    def first(self):
        return self.data[0] if self.data else None

class MockUser:
    def __init__(self, user_id, username, email):
        self.id = user_id
        self.username = username
        self.email = email

class MockContent:
    def __init__(self, content_id, title, content_type, description=None):
        self.id = content_id
        self.title = title
        self.content_type = content_type
        self.description = description
        self.metadata = {}

class MockInteraction:
    def __init__(self, user_id, content_id, interaction_type, rating=None, timestamp=None):
        self.user_id = user_id
        self.content_id = content_id
        self.interaction_type = interaction_type
        self.rating = rating
        self.timestamp = timestamp or time.time()

class MockRedis:
    def __init__(self):
        self.data = {}
        
    def get(self, key):
        return self.data.get(key)
    
    def setex(self, key, ttl, value):
        self.data[key] = value
    
    def delete(self, key):
        if key in self.data:
            del self.data[key]

class RecommendationServiceTester:
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
        print(f"Using temporary directory: {self.temp_dir}")
        
        # Setup mock data
        self.mock_db = MockDB()
        self.mock_redis = MockRedis()
        
        self._create_mock_data()
        
    def _create_mock_data(self):
        """Create mock data for testing"""
        
        # Create mock users
        for i in range(10):
            user = MockUser(i + 1, f"user_{i+1}", f"user{i+1}@example.com")
            self.mock_db.users.append(user)
        
        # Create mock content
        content_types = ["image", "audio", "video", "text"]
        for i in range(20):
            content = MockContent(
                i + 1, 
                f"Content {i+1}", 
                content_types[i % len(content_types)],
                f"Description for content {i+1}"
            )
            self.mock_db.content.append(content)
        
        # Create mock interactions
        interaction_types = ["view", "like", "share", "download"]
        for user_id in range(1, 11):
            for _ in range(np.random.randint(5, 15)):
                content_id = np.random.randint(1, 21)
                interaction_type = np.random.choice(interaction_types)
                rating = np.random.uniform(1, 5) if np.random.random() > 0.3 else None
                
                interaction = MockInteraction(
                    user_id, content_id, interaction_type, rating
                )
                self.mock_db.interactions.append(interaction)
    
    async def test_collaborative_filtering(self):
        """Test collaborative filtering model"""
        print("\n=== Testing Collaborative Filtering ===")
        
        try:
            cf_model = CollaborativeFilteringModel(embedding_dim=32)
            
            # Test training
            print("Training collaborative filtering model...")
            metrics = await cf_model.train(self.mock_db, epochs=5)
            
            if 'error' in metrics:
                print(f"❌ CF Training failed: {metrics['error']}")
                return False
            
            print(f"✅ CF Training completed: RMSE = {metrics.get('rmse', 'N/A')}")
            
            # Test prediction
            print("Testing CF predictions...")
            predictions = await cf_model.predict(1, [1, 2, 3, 4, 5])
            print(f"✅ CF Predictions: {predictions[:3]}...")
            
            # Test user embeddings
            embeddings = await cf_model.get_user_embeddings(1)
            print(f"✅ CF User embeddings shape: {len(embeddings)}")
            
            # Test similar users
            similar_users = await cf_model.get_similar_users(1, top_k=3)
            print(f"✅ CF Similar users: {similar_users}")
            
            return True
            
        except Exception as e:
            print(f"❌ Collaborative Filtering test failed: {str(e)}")
            return False
    
    async def test_content_based(self):
        """Test content-based model"""
        print("\n=== Testing Content-Based Filtering ===")
        
        try:
            content_model = ContentBasedModel(max_features=100, n_components=20)
            
            # Test training
            print("Training content-based model...")
            metrics = await content_model.train(self.mock_db)
            
            if 'error' in metrics:
                print(f"❌ Content-based training failed: {metrics['error']}")
                return False
            
            print(f"✅ Content-based training completed: {metrics.get('num_contents', 0)} contents processed")
            
            # Test prediction
            print("Testing content-based predictions...")
            predictions = await content_model.predict(1, [1, 2, 3, 4, 5])
            print(f"✅ Content-based predictions: {predictions[:3]}...")
            
            # Test similar content
            similar_content = await content_model.get_similar_content(1, top_k=3)
            print(f"✅ Similar content found: {len(similar_content)} items")
            
            return True
            
        except Exception as e:
            print(f"❌ Content-based test failed: {str(e)}")
            return False
    
    async def test_hybrid_model(self):
        """Test hybrid recommendation model"""
        print("\n=== Testing Hybrid Model ===")
        
        try:
            cf_model = CollaborativeFilteringModel(embedding_dim=16)
            content_model = ContentBasedModel(max_features=50, n_components=10)
            hybrid_model = HybridRecommendationModel(cf_model, content_model)
            
            # Train component models first
            await cf_model.train(self.mock_db, epochs=3)
            await content_model.train(self.mock_db)
            
            # Test hybrid recommendations
            print("Testing hybrid recommendations...")
            recommendations = await hybrid_model.recommend(
                user_id=1,
                limit=5,
                db=self.mock_db
            )
            
            print(f"✅ Hybrid recommendations: {len(recommendations)} items")
            
            # Test user profile
            user_profile = await hybrid_model.get_user_profile(1, self.mock_db)
            print(f"✅ User profile generated: {user_profile.get('user_id', 'N/A')}")
            
            # Test explanation
            if recommendations:
                explanation = await hybrid_model.explain_recommendation(
                    1, recommendations[0]['content_id'], self.mock_db
                )
                print(f"✅ Recommendation explanation generated")
            
            return True
            
        except Exception as e:
            print(f"❌ Hybrid model test failed: {str(e)}")
            return False
    
    async def test_deep_learning_models(self):
        """Test deep learning models"""
        print("\n=== Testing Deep Learning Models ===")
        
        try:
            # Test Neural Collaborative Filtering
            print("Testing Neural Collaborative Filtering...")
            ncf_model = NeuralCollaborativeFiltering(
                num_users=10, num_items=20, embedding_dim=16, hidden_dims=[32, 16]
            )
            
            # Test forward pass
            import torch
            user_ids = torch.tensor([0, 1, 2])
            item_ids = torch.tensor([0, 1, 2])
            output = ncf_model(user_ids, item_ids)
            print(f"✅ NCF forward pass: output shape {output.shape}")
            
            # Test DeepFM
            print("Testing DeepFM...")
            deepfm_model = DeepFM(
                field_dims=[10, 20], embedding_dim=8, hidden_dims=[32, 16]
            )
            
            x = torch.tensor([[0, 0], [1, 1], [2, 2]])
            output = deepfm_model(x)
            print(f"✅ DeepFM forward pass: output shape {output.shape}")
            
            # Test VAE
            print("Testing Variational AutoEncoder...")
            vae_model = VariationalAutoEncoder(
                input_dim=20, hidden_dims=[50, 20], latent_dim=10
            )
            
            x = torch.randn(3, 20)
            recon_x, mu, logvar = vae_model(x)
            print(f"✅ VAE forward pass: reconstruction shape {recon_x.shape}")
            
            return True
            
        except Exception as e:
            print(f"❌ Deep learning models test failed: {str(e)}")
            return False
    
    async def test_advanced_recommender(self):
        """Test advanced recommendation engine"""
        print("\n=== Testing Advanced Recommendation Engine ===")
        
        try:
            device = "cpu"  # Force CPU for testing
            advanced_engine = AdvancedRecommendationEngine(self.mock_redis, device)
            
            # Test model initialization
            print("Initializing advanced models...")
            model_configs = {
                'ncf': {
                    'embedding_dim': 16,
                    'hidden_dims': [32, 16]
                }
            }
            
            await advanced_engine.initialize_models(
                num_users=10, num_items=20, model_configs=model_configs
            )
            print(f"✅ Advanced models initialized: {len(advanced_engine.models)} models")
            
            # Test training data preparation
            print("Preparing training data...")
            training_data = await advanced_engine.prepare_training_data(self.mock_db)
            print(f"✅ Training data prepared: {training_data['num_users']} users, {training_data['num_items']} items")
            
            # Test model training (simplified)
            print("Testing model training...")
            results = await advanced_engine.train_models(training_data, ['ncf'])
            print(f"✅ Model training completed: {list(results.keys())}")
            
            # Test prediction
            print("Testing advanced predictions...")
            predictions = await advanced_engine.predict(1, [1, 2, 3, 4, 5])
            print(f"✅ Advanced predictions: {predictions[:3]}...")
            
            return True
            
        except Exception as e:
            print(f"❌ Advanced recommender test failed: {str(e)}")
            return False
    
    async def test_realtime_recommender(self):
        """Test real-time recommendation engine"""
        print("\n=== Testing Real-time Recommendation Engine ===")
        
        try:
            realtime_engine = RealTimeRecommendationEngine(self.mock_redis, max_history_size=50)
            
            # Test event recording
            print("Recording user events...")
            events = [
                UserEvent(1, 1, "view", time.time()),
                UserEvent(1, 2, "like", time.time(), rating=4.5),
                UserEvent(1, 3, "share", time.time()),
                UserEvent(2, 1, "view", time.time()),
                UserEvent(2, 4, "download", time.time(), rating=5.0)
            ]
            
            for event in events:
                await realtime_engine.record_event(event)
            
            print(f"✅ Recorded {len(events)} events")
            
            # Test real-time recommendations
            print("Getting real-time recommendations...")
            recommendations = await realtime_engine.get_real_time_recommendations(1, limit=5)
            print(f"✅ Real-time recommendations: {len(recommendations)} items")
            
            # Test session summary
            print("Getting session summary...")
            session_summary = await realtime_engine.get_user_session_summary(1)
            print(f"✅ Session summary: active = {session_summary.get('session_active', False)}")
            
            # Test system stats
            print("Getting system stats...")
            stats = await realtime_engine.get_real_time_stats()
            print(f"✅ System stats: {stats.get('active_sessions', 0)} active sessions")
            
            return True
            
        except Exception as e:
            print(f"❌ Real-time recommender test failed: {str(e)}")
            return False
    
    async def test_integration(self):
        """Test integration between different components"""
        print("\n=== Testing Integration ===")
        
        try:
            # Create integrated system
            cf_model = CollaborativeFilteringModel(embedding_dim=16)
            content_model = ContentBasedModel(max_features=50, n_components=10)
            hybrid_model = HybridRecommendationModel(cf_model, content_model)
            
            advanced_engine = AdvancedRecommendationEngine(self.mock_redis, "cpu")
            realtime_engine = RealTimeRecommendationEngine(self.mock_redis)
            
            # Train traditional models
            print("Training traditional models...")
            await cf_model.train(self.mock_db, epochs=3)
            await content_model.train(self.mock_db)
            
            # Record some real-time events
            print("Recording real-time events...")
            for i in range(5):
                event = UserEvent(1, i + 1, "view", time.time())
                await realtime_engine.record_event(event)
            
            # Get recommendations from different sources
            print("Getting recommendations from different sources...")
            
            # Traditional hybrid recommendations
            hybrid_recs = await hybrid_model.recommend(1, limit=3, db=self.mock_db)
            print(f"✅ Hybrid recommendations: {len(hybrid_recs)} items")
            
            # Real-time recommendations
            realtime_recs = await realtime_engine.get_real_time_recommendations(1, limit=3)
            print(f"✅ Real-time recommendations: {len(realtime_recs)} items")
            
            # Combine recommendations (simulate main service logic)
            all_recs = []
            
            # Add real-time recommendations
            for rec in realtime_recs:
                all_recs.append({
                    'content_id': rec.content_id,
                    'score': rec.score,
                    'source': 'realtime'
                })
            
            # Add hybrid recommendations
            for rec in hybrid_recs:
                if rec['content_id'] not in [r['content_id'] for r in all_recs]:
                    all_recs.append({
                        'content_id': rec['content_id'],
                        'score': 0.5,  # Mock score
                        'source': 'hybrid'
                    })
            
            print(f"✅ Combined recommendations: {len(all_recs)} items")
            
            return True
            
        except Exception as e:
            print(f"❌ Integration test failed: {str(e)}")
            return False
    
    async def test_performance(self):
        """Test performance of recommendation systems"""
        print("\n=== Testing Performance ===")
        
        try:
            # Test recommendation latency
            cf_model = CollaborativeFilteringModel(embedding_dim=16)
            await cf_model.train(self.mock_db, epochs=2)
            
            # Measure prediction time
            start_time = time.time()
            for _ in range(100):
                predictions = await cf_model.predict(1, [1, 2, 3, 4, 5])
            end_time = time.time()
            
            avg_latency = (end_time - start_time) / 100 * 1000  # ms
            print(f"✅ Average prediction latency: {avg_latency:.2f} ms")
            
            # Test real-time event processing
            realtime_engine = RealTimeRecommendationEngine(self.mock_redis)
            
            start_time = time.time()
            for i in range(100):
                event = UserEvent(1, i % 10 + 1, "view", time.time())
                await realtime_engine.record_event(event)
            end_time = time.time()
            
            avg_event_latency = (end_time - start_time) / 100 * 1000  # ms
            print(f"✅ Average event processing latency: {avg_event_latency:.2f} ms")
            
            # Performance thresholds
            if avg_latency > 100:  # 100ms threshold
                print(f"⚠️  Prediction latency high: {avg_latency:.2f} ms")
            
            if avg_event_latency > 10:  # 10ms threshold
                print(f"⚠️  Event processing latency high: {avg_event_latency:.2f} ms")
            
            return True
            
        except Exception as e:
            print(f"❌ Performance test failed: {str(e)}")
            return False
    
    async def run_all_tests(self):
        """Run all tests"""
        print("🚀 Starting Recommendation Service Tests")
        print("=" * 60)
        
        test_results = {}
        
        # Run individual tests
        test_results['collaborative_filtering'] = await self.test_collaborative_filtering()
        test_results['content_based'] = await self.test_content_based()
        test_results['hybrid_model'] = await self.test_hybrid_model()
        test_results['deep_learning_models'] = await self.test_deep_learning_models()
        test_results['advanced_recommender'] = await self.test_advanced_recommender()
        test_results['realtime_recommender'] = await self.test_realtime_recommender()
        test_results['integration'] = await self.test_integration()
        test_results['performance'] = await self.test_performance()
        
        # Summary
        print("\n" + "=" * 60)
        print("🎉 Test Results Summary:")
        
        passed = sum(test_results.values())
        total = len(test_results)
        
        for test_name, result in test_results.items():
            status = "✅ PASSED" if result else "❌ FAILED"
            print(f"  {test_name}: {status}")
        
        print(f"\nOverall: {passed}/{total} tests passed")
        
        if passed == total:
            print("🎉 All tests passed!")
        else:
            print(f"⚠️  {total - passed} tests failed")
        
        return passed == total
    
    def cleanup(self):
        """Clean up temporary files"""
        try:
            shutil.rmtree(self.temp_dir)
            print(f"✅ Cleaned up temporary directory: {self.temp_dir}")
        except Exception as e:
            print(f"❌ Failed to clean up: {str(e)}")

async def main():
    """Main test function"""
    
    tester = RecommendationServiceTester()
    
    try:
        success = await tester.run_all_tests()
        return success
    except KeyboardInterrupt:
        print("\n⚠️  Tests interrupted by user")
        return False
    except Exception as e:
        print(f"\n❌ Test suite failed: {str(e)}")
        return False
    finally:
        tester.cleanup()

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
"""
Kafka Consumer Service for Recommendation System
Consumes events and updates recommendation models
"""

import logging
import os
import sys
import time
from typing import Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kafka_consumer import MultiTopicConsumer, setup_signal_handlers
from event_store import get_event_store

# Import recommendation system components
try:
    from recommendation_service.models.real_time_recommender import RealTimeRecommender
    from recommendation_service.engines.feature_engineering import FeatureEngineer
except ImportError:
    logger.warning("Recommendation service components not available")
    RealTimeRecommender = None
    FeatureEngineer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RecommendationEventProcessor:
    """Event processor for recommendation system"""
    
    def __init__(self):
        # Initialize event store
        self.event_store = get_event_store(
            os.getenv("DATABASE_URL", "postgresql://postgres:postgres@postgres:5432/events")
        )
        
        # Initialize Kafka consumer
        self.consumer = MultiTopicConsumer(
            bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
        )
        
        # Initialize recommendation components
        self.real_time_recommender = None
        self.feature_engineer = None
        self._initialize_recommendation_components()
        
        # Setup event handlers
        self._setup_handlers()
        
        # Statistics
        self.processed_events = 0
        self.failed_events = 0
        self.start_time = datetime.now()
        
        # Batch processing
        self.batch_events = []
        self.batch_size = 100
        self.last_batch_process = datetime.now()
        self.batch_interval = timedelta(minutes=5)
    
    def _initialize_recommendation_components(self):
        """Initialize recommendation system components"""
        try:
            if RealTimeRecommender:
                self.real_time_recommender = RealTimeRecommender()
                logger.info("Real-time recommender initialized")
            
            if FeatureEngineer:
                self.feature_engineer = FeatureEngineer()
                logger.info("Feature engineer initialized")
                
        except Exception as e:
            logger.error(f"Failed to initialize recommendation components: {str(e)}")
    
    def _setup_handlers(self):
        """Setup event handlers for different topics"""
        
        def handle_user_activity(event: Dict[str, Any]):
            """Handle user activity events for recommendation system"""
            try:
                logger.debug(f"Processing user activity for recommendations: {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process for real-time recommendations
                    self._process_user_activity_for_recommendations(event)
                    
                    # Add to batch for periodic processing
                    self.batch_events.append(event)
                    self._check_batch_processing()
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store user activity event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing user activity event: {str(e)}")
        
        def handle_recommendation_click(event: Dict[str, Any]):
            """Handle recommendation click events"""
            try:
                logger.info(f"Processing recommendation click feedback: {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process recommendation feedback immediately
                    self._process_recommendation_feedback(event)
                    
                    # Update real-time models
                    self._update_real_time_models(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store recommendation click event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing recommendation click event: {str(e)}")
        
        def handle_content_upload(event: Dict[str, Any]):
            """Handle content upload events for content-based recommendations"""
            try:
                logger.info(f"Processing content upload for recommendations: {event.get('content_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process new content for recommendations
                    self._process_new_content(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store content upload event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing content upload event: {str(e)}")
        
        def handle_search_event(event: Dict[str, Any]):
            """Handle search events for recommendation insights"""
            try:
                logger.debug(f"Processing search event for recommendations: {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Extract search intent for recommendations
                    self._process_search_intent(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store search event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing search event: {str(e)}")
        
        # Register handlers with consumer
        self.consumer.add_topic_consumer('user_activity', 'recommendation_user_activity', handle_user_activity)
        self.consumer.add_topic_consumer('recommendation_clicks', 'recommendation_clicks_processor', handle_recommendation_click)
        self.consumer.add_topic_consumer('content_uploads', 'recommendation_content', handle_content_upload)
        self.consumer.add_topic_consumer('search_events', 'recommendation_search', handle_search_event)
    
    def _process_user_activity_for_recommendations(self, event: Dict[str, Any]):
        """Process user activity for recommendation system"""
        user_id = event.get('user_id')
        activity_type = event.get('activity_type')
        details = event.get('details', {})
        
        # Extract relevant information for recommendations
        if activity_type == 'content_view':
            item_id = details.get('item_id')
            duration = details.get('duration_seconds', 0)
            
            # Implicit feedback: longer view time = higher interest
            implicit_rating = min(5.0, max(1.0, duration / 60))  # Convert to 1-5 scale
            
            if self.real_time_recommender and item_id:
                self.real_time_recommender.update_user_item_interaction(
                    user_id, item_id, implicit_rating, 'view'
                )
        
        elif activity_type == 'item_interaction':
            item_id = details.get('item_id')
            interaction_type = details.get('interaction_type')
            
            # Map interaction types to ratings
            rating_map = {
                'like': 4.0,
                'share': 4.5,
                'comment': 3.5,
                'bookmark': 4.0,
                'download': 5.0
            }
            
            rating = rating_map.get(interaction_type, 3.0)
            
            if self.real_time_recommender and item_id:
                self.real_time_recommender.update_user_item_interaction(
                    user_id, item_id, rating, interaction_type
                )
        
        logger.debug(f"Processed user activity for recommendations: {user_id} - {activity_type}")
    
    def _process_recommendation_feedback(self, event: Dict[str, Any]):
        """Process recommendation click feedback"""
        user_id = event.get('user_id')
        item_id = event.get('item_id')
        position = event.get('position', 0)
        recommendation_id = event.get('recommendation_id')
        context = event.get('context', {})
        
        # Calculate click-through rate impact
        # Higher positions (lower numbers) should have higher impact
        position_weight = 1.0 / (position + 1) if position >= 0 else 1.0
        
        # Base rating for click (positive feedback)
        click_rating = 3.5 + position_weight
        
        # Update real-time recommender
        if self.real_time_recommender:
            self.real_time_recommender.update_user_item_interaction(
                user_id, item_id, click_rating, 'click'
            )
            
            # Update recommendation algorithm performance
            algorithm = context.get('algorithm')
            if algorithm:
                self.real_time_recommender.update_algorithm_performance(
                    algorithm, recommendation_id, 'click', position
                )
        
        logger.info(f"Processed recommendation feedback: {user_id} clicked {item_id} at position {position}")
    
    def _update_real_time_models(self, event: Dict[str, Any]):
        """Update real-time recommendation models"""
        if not self.real_time_recommender:
            return
        
        user_id = event.get('user_id')
        item_id = event.get('item_id')
        
        try:
            # Trigger model updates
            self.real_time_recommender.update_user_profile(user_id)
            self.real_time_recommender.update_item_popularity(item_id)
            
            # Check if we need to retrain models
            if self._should_trigger_retraining():
                self._trigger_model_retraining()
                
        except Exception as e:
            logger.error(f"Error updating real-time models: {str(e)}")
    
    def _process_new_content(self, event: Dict[str, Any]):
        """Process new content for content-based recommendations"""
        content_id = event.get('content_id')
        content_type = event.get('content_type')
        content_metadata = event.get('content_metadata', {})
        user_id = event.get('user_id')
        
        if self.feature_engineer:
            try:
                # Extract content features
                content_features = self.feature_engineer.extract_content_features(
                    content_id, content_type, content_metadata
                )
                
                # Update content similarity indices
                if content_features:
                    self.real_time_recommender.add_new_item(content_id, content_features)
                    
                    # Update user profile based on uploaded content
                    if user_id:
                        self.real_time_recommender.update_user_content_preferences(
                            user_id, content_features
                        )
                
            except Exception as e:
                logger.error(f"Error processing new content: {str(e)}")
        
        logger.debug(f"Processed new content: {content_id} ({content_type})")
    
    def _process_search_intent(self, event: Dict[str, Any]):
        """Process search events to understand user intent"""
        user_id = event.get('user_id')
        query = event.get('query')
        results_count = event.get('results_count', 0)
        search_type = event.get('search_type')
        
        if self.real_time_recommender and query:
            # Extract search intent and update user interests
            search_keywords = query.lower().split()
            
            # Update user interest profile based on search
            self.real_time_recommender.update_user_search_interests(
                user_id, search_keywords, search_type
            )
            
            # If search returned few results, note this for content gap analysis
            if results_count < 5:
                self.real_time_recommender.record_content_gap(query, search_type)
        
        logger.debug(f"Processed search intent: {user_id} searched for '{query}'")
    
    def _check_batch_processing(self):
        """Check if batch processing should be triggered"""
        current_time = datetime.now()
        
        if (len(self.batch_events) >= self.batch_size or 
            current_time - self.last_batch_process >= self.batch_interval):
            
            self._process_batch_events()
            self.batch_events = []
            self.last_batch_process = current_time
    
    def _process_batch_events(self):
        """Process events in batch for efficiency"""
        if not self.batch_events:
            return
        
        try:
            logger.info(f"Processing batch of {len(self.batch_events)} events")
            
            # Group events by type
            user_activities = [e for e in self.batch_events if e.get('event_type') == 'user_activity']
            
            if user_activities and self.feature_engineer:
                # Batch update user profiles
                user_profiles = {}
                for event in user_activities:
                    user_id = event.get('user_id')
                    if user_id not in user_profiles:
                        user_profiles[user_id] = []
                    user_profiles[user_id].append(event)
                
                # Update profiles in batch
                for user_id, events in user_profiles.items():
                    self._batch_update_user_profile(user_id, events)
            
            logger.info(f"Completed batch processing of {len(self.batch_events)} events")
            
        except Exception as e:
            logger.error(f"Error in batch processing: {str(e)}")
    
    def _batch_update_user_profile(self, user_id: str, events: list):
        """Update user profile with batch of events"""
        if not self.real_time_recommender:
            return
        
        try:
            # Aggregate user activities
            activity_summary = {}
            for event in events:
                activity_type = event.get('activity_type')
                activity_summary[activity_type] = activity_summary.get(activity_type, 0) + 1
            
            # Update user profile with aggregated data
            self.real_time_recommender.batch_update_user_profile(user_id, activity_summary)
            
        except Exception as e:
            logger.error(f"Error in batch user profile update: {str(e)}")
    
    def _should_trigger_retraining(self) -> bool:
        """Check if model retraining should be triggered"""
        # Simple heuristic: retrain every 1000 processed events
        return self.processed_events % 1000 == 0 and self.processed_events > 0
    
    def _trigger_model_retraining(self):
        """Trigger model retraining process"""
        try:
            logger.info("Triggering model retraining based on new data")
            
            # Get recent training data from event store
            training_data = self.event_store.get_recommendation_feedback_for_training(days_back=7)
            
            if len(training_data) > 100:  # Minimum data threshold
                # Trigger retraining (this could be an async task or API call)
                self._schedule_model_retraining(training_data)
            else:
                logger.info("Insufficient data for model retraining")
                
        except Exception as e:
            logger.error(f"Error triggering model retraining: {str(e)}")
    
    def _schedule_model_retraining(self, training_data: pd.DataFrame):
        """Schedule model retraining with new data"""
        # This could trigger an Airflow DAG, send a message to a queue,
        # or call a training API endpoint
        
        logger.info(f"Scheduling model retraining with {len(training_data)} samples")
        
        # For now, just log the action
        # In production, this would trigger the ML training pipeline
        
        # Example: Call training API
        # training_api.trigger_retraining(training_data.to_dict('records'))
        
        # Example: Send message to training queue
        # training_queue.send_message({'action': 'retrain', 'data_size': len(training_data)})
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics"""
        uptime = datetime.now() - self.start_time
        
        return {
            'processed_events': self.processed_events,
            'failed_events': self.failed_events,
            'success_rate': self.processed_events / (self.processed_events + self.failed_events) if (self.processed_events + self.failed_events) > 0 else 0,
            'uptime_seconds': uptime.total_seconds(),
            'events_per_second': self.processed_events / uptime.total_seconds() if uptime.total_seconds() > 0 else 0,
            'batch_events_pending': len(self.batch_events),
            'start_time': self.start_time.isoformat()
        }
    
    def start(self):
        """Start the recommendation event processor"""
        logger.info("Starting Recommendation Event Processor")
        
        # Setup signal handlers for graceful shutdown
        setup_signal_handlers(self.consumer)
        
        try:
            # Start consuming from all topics
            self.consumer.start_all()
            
            # Keep the main thread alive and log statistics periodically
            while True:
                time.sleep(60)  # Log stats every minute
                stats = self.get_statistics()
                logger.info(f"Recommendation Event Processor Stats: {stats}")
                
                # Process any pending batch events
                self._check_batch_processing()
                
        except KeyboardInterrupt:
            logger.info("Received interrupt signal, shutting down...")
        except Exception as e:
            logger.error(f"Recommendation event processor error: {str(e)}")
        finally:
            # Process any remaining batch events
            if self.batch_events:
                self._process_batch_events()
            
            self.consumer.stop_all()
            logger.info("Recommendation Event Processor stopped")

def main():
    """Main entry point"""
    processor = RecommendationEventProcessor()
    processor.start()

if __name__ == "__main__":
    main()
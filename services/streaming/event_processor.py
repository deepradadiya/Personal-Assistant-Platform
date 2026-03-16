"""
Event Processor Service
Main service that consumes Kafka events and processes them
"""

import logging
import os
import time
from typing import Dict, Any
from kafka_consumer import MultiTopicConsumer, setup_signal_handlers
from event_store import get_event_store
from datetime import datetime
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EventProcessor:
    """Main event processing service"""
    
    def __init__(self):
        # Initialize event store
        self.event_store = get_event_store(
            os.getenv("DATABASE_URL", "postgresql://postgres:postgres@postgres:5432/events")
        )
        
        # Initialize Kafka consumer
        self.consumer = MultiTopicConsumer(
            bootstrap_servers=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
        )
        
        # Setup event handlers
        self._setup_handlers()
        
        # Statistics
        self.processed_events = 0
        self.failed_events = 0
        self.start_time = datetime.now()
    
    def _setup_handlers(self):
        """Setup event handlers for different topics"""
        
        # User activity handler
        def handle_user_activity(event: Dict[str, Any]):
            try:
                logger.info(f"Processing user activity: {event.get('activity_type')} for user {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Additional processing based on activity type
                    activity_type = event.get('activity_type')
                    
                    if activity_type == 'page_view':
                        self._process_page_view(event)
                    elif activity_type == 'item_interaction':
                        self._process_item_interaction(event)
                    elif activity_type == 'session_start':
                        self._process_session_start(event)
                    elif activity_type == 'session_end':
                        self._process_session_end(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store user activity event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing user activity event: {str(e)}")
        
        # Recommendation click handler
        def handle_recommendation_click(event: Dict[str, Any]):
            try:
                logger.info(f"Processing recommendation click for user {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process recommendation feedback
                    self._process_recommendation_feedback(event)
                    
                    # Update real-time recommendation models
                    self._update_recommendation_models(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store recommendation click event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing recommendation click event: {str(e)}")
        
        # Content upload handler
        def handle_content_upload(event: Dict[str, Any]):
            try:
                logger.info(f"Processing content upload for user {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process content metadata
                    self._process_content_metadata(event)
                    
                    # Update content catalog
                    self._update_content_catalog(event)
                    
                    # Trigger content analysis
                    self._trigger_content_analysis(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store content upload event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing content upload event: {str(e)}")
        
        # Search event handler
        def handle_search_event(event: Dict[str, Any]):
            try:
                logger.info(f"Processing search event for user {event.get('user_id')}")
                
                # Store event in database
                success = self.event_store.store_event(event)
                
                if success:
                    self.processed_events += 1
                    
                    # Process search analytics
                    self._process_search_analytics(event)
                    
                    # Update search relevance models
                    self._update_search_models(event)
                    
                else:
                    self.failed_events += 1
                    logger.error(f"Failed to store search event: {event.get('event_id')}")
                    
            except Exception as e:
                self.failed_events += 1
                logger.error(f"Error processing search event: {str(e)}")
        
        # Register handlers with consumer
        self.consumer.add_topic_consumer('user_activity', 'user_activity_processor', handle_user_activity)
        self.consumer.add_topic_consumer('recommendation_clicks', 'recommendation_processor', handle_recommendation_click)
        self.consumer.add_topic_consumer('content_uploads', 'content_processor', handle_content_upload)
        self.consumer.add_topic_consumer('search_events', 'search_processor', handle_search_event)
    
    def _process_page_view(self, event: Dict[str, Any]):
        """Process page view activity"""
        details = event.get('details', {})
        page_url = details.get('page_url')
        duration = details.get('duration_seconds')
        
        logger.debug(f"Page view: {page_url} for {duration} seconds")
        
        # Here you could:
        # - Update user interest profiles
        # - Track popular pages
        # - Calculate engagement metrics
    
    def _process_item_interaction(self, event: Dict[str, Any]):
        """Process item interaction activity"""
        details = event.get('details', {})
        item_id = details.get('item_id')
        interaction_type = details.get('interaction_type')
        
        logger.debug(f"Item interaction: {interaction_type} on item {item_id}")
        
        # Here you could:
        # - Update item popularity scores
        # - Track user preferences
        # - Generate implicit feedback for recommendations
    
    def _process_session_start(self, event: Dict[str, Any]):
        """Process session start activity"""
        session_id = event.get('session_id')
        user_id = event.get('user_id')
        
        logger.debug(f"Session started: {session_id} for user {user_id}")
        
        # Here you could:
        # - Initialize session tracking
        # - Load user context
        # - Prepare personalized recommendations
    
    def _process_session_end(self, event: Dict[str, Any]):
        """Process session end activity"""
        session_id = event.get('session_id')
        details = event.get('details', {})
        duration = details.get('session_duration_seconds')
        
        logger.debug(f"Session ended: {session_id}, duration: {duration} seconds")
        
        # Here you could:
        # - Calculate session metrics
        # - Update user engagement scores
        # - Trigger batch processing
    
    def _process_recommendation_feedback(self, event: Dict[str, Any]):
        """Process recommendation click feedback"""
        user_id = event.get('user_id')
        item_id = event.get('item_id')
        position = event.get('position')
        recommendation_id = event.get('recommendation_id')
        
        logger.debug(f"Recommendation feedback: user {user_id} clicked item {item_id} at position {position}")
        
        # Here you could:
        # - Update click-through rates
        # - Adjust recommendation scores
        # - Train online learning models
        # - A/B test different algorithms
    
    def _update_recommendation_models(self, event: Dict[str, Any]):
        """Update recommendation models with new feedback"""
        # This would typically involve:
        # - Updating user-item interaction matrices
        # - Recomputing similarity scores
        # - Updating neural network weights
        # - Triggering model retraining if needed
        
        logger.debug("Updated recommendation models with new feedback")
    
    def _process_content_metadata(self, event: Dict[str, Any]):
        """Process content metadata"""
        content_id = event.get('content_id')
        content_type = event.get('content_type')
        metadata = event.get('content_metadata', {})
        
        logger.debug(f"Processing content metadata for {content_type}: {content_id}")
        
        # Here you could:
        # - Extract content features
        # - Generate content embeddings
        # - Update content similarity indices
    
    def _update_content_catalog(self, event: Dict[str, Any]):
        """Update content catalog with new content"""
        # This would typically involve:
        # - Adding content to search index
        # - Updating content categories
        # - Computing content similarity
        # - Generating content recommendations
        
        logger.debug("Updated content catalog with new content")
    
    def _trigger_content_analysis(self, event: Dict[str, Any]):
        """Trigger content analysis pipeline"""
        content_id = event.get('content_id')
        content_type = event.get('content_type')
        
        # This would typically trigger:
        # - Image/video analysis
        # - Text processing and NLP
        # - Audio transcription
        # - Content moderation
        
        logger.debug(f"Triggered content analysis for {content_type}: {content_id}")
    
    def _process_search_analytics(self, event: Dict[str, Any]):
        """Process search analytics"""
        query = event.get('query')
        results_count = event.get('results_count')
        search_type = event.get('search_type')
        
        logger.debug(f"Search analytics: '{query}' ({search_type}) returned {results_count} results")
        
        # Here you could:
        # - Track popular queries
        # - Identify zero-result queries
        # - Update search suggestions
        # - Analyze search patterns
    
    def _update_search_models(self, event: Dict[str, Any]):
        """Update search relevance models"""
        # This would typically involve:
        # - Learning from search interactions
        # - Updating ranking algorithms
        # - Improving query understanding
        # - Personalizing search results
        
        logger.debug("Updated search models with new search data")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics"""
        uptime = datetime.now() - self.start_time
        
        return {
            'processed_events': self.processed_events,
            'failed_events': self.failed_events,
            'success_rate': self.processed_events / (self.processed_events + self.failed_events) if (self.processed_events + self.failed_events) > 0 else 0,
            'uptime_seconds': uptime.total_seconds(),
            'events_per_second': self.processed_events / uptime.total_seconds() if uptime.total_seconds() > 0 else 0,
            'start_time': self.start_time.isoformat()
        }
    
    def start(self):
        """Start the event processor"""
        logger.info("Starting Event Processor Service")
        
        # Setup signal handlers for graceful shutdown
        setup_signal_handlers(self.consumer)
        
        try:
            # Start consuming from all topics
            self.consumer.start_all()
            
            # Keep the main thread alive and log statistics periodically
            while True:
                time.sleep(60)  # Log stats every minute
                stats = self.get_statistics()
                logger.info(f"Event Processor Stats: {stats}")
                
        except KeyboardInterrupt:
            logger.info("Received interrupt signal, shutting down...")
        except Exception as e:
            logger.error(f"Event processor error: {str(e)}")
        finally:
            self.consumer.stop_all()
            logger.info("Event Processor Service stopped")

def main():
    """Main entry point"""
    processor = EventProcessor()
    processor.start()

if __name__ == "__main__":
    main()
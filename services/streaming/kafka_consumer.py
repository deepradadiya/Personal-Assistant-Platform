"""
Kafka Consumer for Event Processing
Handles consuming events from Kafka topics and processing them
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Callable, Optional
from kafka import KafkaConsumer
from kafka.errors import KafkaError
import threading
import time
import signal
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EventConsumer:
    """Kafka consumer for processing events"""
    
    def __init__(self, bootstrap_servers: str = "kafka:9092", 
                 group_id: str = "event_processor"):
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self.consumer = None
        self.running = False
        self.handlers = {}
        self.threads = []
        
    def _connect(self, topics: List[str]):
        """Initialize Kafka consumer connection"""
        try:
            self.consumer = KafkaConsumer(
                *topics,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                key_deserializer=lambda k: k.decode('utf-8') if k else None,
                auto_offset_reset='earliest',
                enable_auto_commit=True,
                auto_commit_interval_ms=1000,
                session_timeout_ms=30000,
                heartbeat_interval_ms=3000,
                max_poll_records=100
            )
            logger.info(f"Connected to Kafka consumer for topics: {topics}")
        except Exception as e:
            logger.error(f"Failed to connect to Kafka consumer: {str(e)}")
            raise
    
    def register_handler(self, event_type: str, handler: Callable[[Dict[str, Any]], None]):
        """Register event handler for specific event type"""
        self.handlers[event_type] = handler
        logger.info(f"Registered handler for event type: {event_type}")
    
    def process_event(self, event: Dict[str, Any]) -> bool:
        """Process a single event"""
        try:
            event_type = event.get('event_type')
            if not event_type:
                logger.warning("Event missing event_type field")
                return False
            
            handler = self.handlers.get(event_type)
            if not handler:
                logger.warning(f"No handler registered for event type: {event_type}")
                return False
            
            # Call the handler
            handler(event)
            return True
            
        except Exception as e:
            logger.error(f"Error processing event: {str(e)}")
            logger.error(f"Event data: {event}")
            return False
    
    def start_consuming(self, topics: List[str]):
        """Start consuming events from specified topics"""
        self._connect(topics)
        self.running = True
        
        logger.info(f"Starting to consume from topics: {topics}")
        
        try:
            for message in self.consumer:
                if not self.running:
                    break
                
                try:
                    event = message.value
                    topic = message.topic
                    partition = message.partition
                    offset = message.offset
                    
                    logger.debug(f"Received event from {topic}:{partition}:{offset}")
                    
                    # Process the event
                    success = self.process_event(event)
                    
                    if success:
                        logger.debug(f"Successfully processed event {event.get('event_id')}")
                    else:
                        logger.warning(f"Failed to process event {event.get('event_id')}")
                        
                except Exception as e:
                    logger.error(f"Error processing message: {str(e)}")
                    continue
                    
        except KeyboardInterrupt:
            logger.info("Received interrupt signal, stopping consumer...")
        except Exception as e:
            logger.error(f"Consumer error: {str(e)}")
        finally:
            self.stop()
    
    def start_consuming_async(self, topics: List[str]):
        """Start consuming events asynchronously in a separate thread"""
        def consume_worker():
            self.start_consuming(topics)
        
        thread = threading.Thread(target=consume_worker, daemon=True)
        thread.start()
        self.threads.append(thread)
        logger.info(f"Started async consumer thread for topics: {topics}")
        return thread
    
    def stop(self):
        """Stop the consumer"""
        self.running = False
        if self.consumer:
            self.consumer.close()
            logger.info("Kafka consumer stopped")
    
    def wait_for_threads(self):
        """Wait for all consumer threads to complete"""
        for thread in self.threads:
            thread.join()

class MultiTopicConsumer:
    """Consumer that handles multiple topics with different handlers"""
    
    def __init__(self, bootstrap_servers: str = "kafka:9092"):
        self.bootstrap_servers = bootstrap_servers
        self.consumers = {}
        self.running = False
    
    def add_topic_consumer(self, topic: str, group_id: str, 
                          handler: Callable[[Dict[str, Any]], None]):
        """Add a consumer for a specific topic"""
        consumer = EventConsumer(self.bootstrap_servers, group_id)
        
        # Register handler based on topic
        if topic == 'user_activity':
            consumer.register_handler('user_activity', handler)
        elif topic == 'recommendation_clicks':
            consumer.register_handler('recommendation_click', handler)
        elif topic == 'content_uploads':
            consumer.register_handler('content_upload', handler)
        elif topic == 'search_events':
            consumer.register_handler('search_event', handler)
        else:
            # For custom topics, register a generic handler
            consumer.register_handler('custom_event', handler)
        
        self.consumers[topic] = consumer
        logger.info(f"Added consumer for topic: {topic}")
    
    def start_all(self):
        """Start all topic consumers"""
        self.running = True
        
        for topic, consumer in self.consumers.items():
            consumer.start_consuming_async([topic])
        
        logger.info(f"Started all consumers for topics: {list(self.consumers.keys())}")
    
    def stop_all(self):
        """Stop all consumers"""
        self.running = False
        
        for consumer in self.consumers.values():
            consumer.stop()
        
        # Wait for all threads to complete
        for consumer in self.consumers.values():
            consumer.wait_for_threads()
        
        logger.info("All consumers stopped")

# Event handler functions for different event types
def handle_user_activity(event: Dict[str, Any]):
    """Handle user activity events"""
    logger.info(f"Processing user activity: {event.get('activity_type')} for user {event.get('user_id')}")
    
    # Extract event data
    user_id = event.get('user_id')
    activity_type = event.get('activity_type')
    details = event.get('details', {})
    timestamp = event.get('timestamp')
    
    # Here you would typically:
    # 1. Store the event in PostgreSQL
    # 2. Update user behavior models
    # 3. Trigger real-time recommendations if needed
    
    # For now, just log the event
    logger.info(f"User {user_id} performed {activity_type} at {timestamp}")

def handle_recommendation_click(event: Dict[str, Any]):
    """Handle recommendation click events"""
    logger.info(f"Processing recommendation click for user {event.get('user_id')}")
    
    # Extract event data
    user_id = event.get('user_id')
    recommendation_id = event.get('recommendation_id')
    item_id = event.get('item_id')
    position = event.get('position')
    context = event.get('context', {})
    
    # Here you would typically:
    # 1. Store the click event in PostgreSQL
    # 2. Update recommendation model feedback
    # 3. Adjust recommendation scores
    # 4. Trigger model retraining if needed
    
    logger.info(f"User {user_id} clicked recommendation {recommendation_id} (item: {item_id}, position: {position})")

def handle_content_upload(event: Dict[str, Any]):
    """Handle content upload events"""
    logger.info(f"Processing content upload for user {event.get('user_id')}")
    
    # Extract event data
    user_id = event.get('user_id')
    content_id = event.get('content_id')
    content_type = event.get('content_type')
    content_metadata = event.get('content_metadata', {})
    
    # Here you would typically:
    # 1. Store the upload event in PostgreSQL
    # 2. Update content catalog
    # 3. Trigger content analysis and indexing
    # 4. Update user profile with content preferences
    
    logger.info(f"User {user_id} uploaded {content_type} content: {content_id}")

def handle_search_event(event: Dict[str, Any]):
    """Handle search events"""
    logger.info(f"Processing search event for user {event.get('user_id')}")
    
    # Extract event data
    user_id = event.get('user_id')
    query = event.get('query')
    results_count = event.get('results_count')
    search_type = event.get('search_type')
    
    # Here you would typically:
    # 1. Store the search event in PostgreSQL
    # 2. Update search analytics
    # 3. Improve search relevance models
    # 4. Update user interest profiles
    
    logger.info(f"User {user_id} searched for '{query}' ({search_type}): {results_count} results")

# Utility function to set up signal handlers for graceful shutdown
def setup_signal_handlers(consumer):
    """Setup signal handlers for graceful shutdown"""
    def signal_handler(signum, frame):
        logger.info(f"Received signal {signum}, shutting down gracefully...")
        consumer.stop_all()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
"""
Kafka Producer for Event Streaming
Handles publishing events to Kafka topics
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from kafka import KafkaProducer
from kafka.errors import KafkaError
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EventProducer:
    """Kafka producer for streaming events"""
    
    def __init__(self, bootstrap_servers: str = "kafka:9092"):
        self.bootstrap_servers = bootstrap_servers
        self.producer = None
        self._connect()
    
    def _connect(self):
        """Initialize Kafka producer connection"""
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: str(k).encode('utf-8') if k else None,
                acks='all',  # Wait for all replicas to acknowledge
                retries=3,
                retry_backoff_ms=1000,
                request_timeout_ms=30000,
                compression_type='gzip'
            )
            logger.info(f"Connected to Kafka at {self.bootstrap_servers}")
        except Exception as e:
            logger.error(f"Failed to connect to Kafka: {str(e)}")
            raise
    
    def _create_base_event(self, event_type: str, user_id: str = None) -> Dict[str, Any]:
        """Create base event structure"""
        return {
            'event_id': str(uuid.uuid4()),
            'event_type': event_type,
            'timestamp': datetime.utcnow().isoformat(),
            'user_id': user_id,
            'session_id': None,  # Can be set by caller
            'metadata': {}
        }
    
    def publish_user_activity(self, user_id: str, activity_type: str, 
                            details: Dict[str, Any], session_id: str = None) -> bool:
        """Publish user activity event"""
        try:
            event = self._create_base_event('user_activity', user_id)
            event.update({
                'session_id': session_id,
                'activity_type': activity_type,
                'details': details,
                'metadata': {
                    'source': 'api_gateway',
                    'version': '1.0'
                }
            })
            
            # Use user_id as partition key for ordered processing per user
            future = self.producer.send(
                topic='user_activity',
                key=user_id,
                value=event
            )
            
            # Wait for confirmation
            record_metadata = future.get(timeout=10)
            logger.info(f"User activity event published: {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish user activity event: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error publishing user activity: {str(e)}")
            return False
    
    def publish_recommendation_click(self, user_id: str, recommendation_id: str,
                                   item_id: str, position: int, context: Dict[str, Any],
                                   session_id: str = None) -> bool:
        """Publish recommendation click event"""
        try:
            event = self._create_base_event('recommendation_click', user_id)
            event.update({
                'session_id': session_id,
                'recommendation_id': recommendation_id,
                'item_id': item_id,
                'position': position,
                'context': context,
                'metadata': {
                    'source': 'recommendation_service',
                    'version': '1.0'
                }
            })
            
            future = self.producer.send(
                topic='recommendation_clicks',
                key=user_id,
                value=event
            )
            
            record_metadata = future.get(timeout=10)
            logger.info(f"Recommendation click event published: {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish recommendation click event: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error publishing recommendation click: {str(e)}")
            return False
    
    def publish_content_upload(self, user_id: str, content_id: str, content_type: str,
                             content_metadata: Dict[str, Any], session_id: str = None) -> bool:
        """Publish content upload event"""
        try:
            event = self._create_base_event('content_upload', user_id)
            event.update({
                'session_id': session_id,
                'content_id': content_id,
                'content_type': content_type,
                'content_metadata': content_metadata,
                'metadata': {
                    'source': 'multimodal_service',
                    'version': '1.0'
                }
            })
            
            future = self.producer.send(
                topic='content_uploads',
                key=user_id,
                value=event
            )
            
            record_metadata = future.get(timeout=10)
            logger.info(f"Content upload event published: {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish content upload event: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error publishing content upload: {str(e)}")
            return False
    
    def publish_search_event(self, user_id: str, query: str, results_count: int,
                           search_type: str, filters: Dict[str, Any] = None,
                           session_id: str = None) -> bool:
        """Publish search event"""
        try:
            event = self._create_base_event('search_event', user_id)
            event.update({
                'session_id': session_id,
                'query': query,
                'results_count': results_count,
                'search_type': search_type,
                'filters': filters or {},
                'metadata': {
                    'source': 'search_service',
                    'version': '1.0'
                }
            })
            
            future = self.producer.send(
                topic='search_events',
                key=user_id,
                value=event
            )
            
            record_metadata = future.get(timeout=10)
            logger.info(f"Search event published: {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish search event: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error publishing search event: {str(e)}")
            return False
    
    def publish_custom_event(self, topic: str, event_data: Dict[str, Any], 
                           key: str = None) -> bool:
        """Publish custom event to specified topic"""
        try:
            # Add base event fields if not present
            if 'event_id' not in event_data:
                event_data['event_id'] = str(uuid.uuid4())
            if 'timestamp' not in event_data:
                event_data['timestamp'] = datetime.utcnow().isoformat()
            
            future = self.producer.send(
                topic=topic,
                key=key,
                value=event_data
            )
            
            record_metadata = future.get(timeout=10)
            logger.info(f"Custom event published: {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish custom event: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error publishing custom event: {str(e)}")
            return False
    
    def flush(self):
        """Flush any pending messages"""
        if self.producer:
            self.producer.flush()
    
    def close(self):
        """Close the producer connection"""
        if self.producer:
            self.producer.close()
            logger.info("Kafka producer connection closed")

# Singleton instance for global use
_producer_instance = None

def get_event_producer() -> EventProducer:
    """Get singleton event producer instance"""
    global _producer_instance
    if _producer_instance is None:
        _producer_instance = EventProducer()
    return _producer_instance

def close_event_producer():
    """Close the global event producer"""
    global _producer_instance
    if _producer_instance:
        _producer_instance.close()
        _producer_instance = None
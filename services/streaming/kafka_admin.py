"""
Kafka Admin Utilities
Handles topic creation, management, and monitoring
"""

import logging
from typing import List, Dict, Any
from kafka.admin import KafkaAdminClient, ConfigResource, ConfigResourceType
from kafka.admin.config_resource import ConfigResource
from kafka import TopicPartition
from kafka.structs import TopicPartition
from kafka.admin.new_topic import NewTopic
from kafka.errors import TopicAlreadyExistsError, KafkaError
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KafkaAdmin:
    """Kafka administration utilities"""
    
    def __init__(self, bootstrap_servers: str = "kafka:9092"):
        self.bootstrap_servers = bootstrap_servers
        self.admin_client = None
        self._connect()
    
    def _connect(self):
        """Initialize Kafka admin client"""
        try:
            self.admin_client = KafkaAdminClient(
                bootstrap_servers=self.bootstrap_servers,
                client_id='kafka_admin'
            )
            logger.info(f"Connected to Kafka admin at {self.bootstrap_servers}")
        except Exception as e:
            logger.error(f"Failed to connect to Kafka admin: {str(e)}")
            raise
    
    def create_topics(self, topics_config: List[Dict[str, Any]]) -> bool:
        """Create Kafka topics"""
        try:
            topics = []
            for config in topics_config:
                topic = NewTopic(
                    name=config['name'],
                    num_partitions=config.get('partitions', 3),
                    replication_factor=config.get('replication_factor', 1),
                    topic_configs=config.get('configs', {})
                )
                topics.append(topic)
            
            # Create topics
            fs = self.admin_client.create_topics(new_topics=topics, validate_only=False)
            
            # Wait for creation to complete
            for topic_name, future in fs.items():
                try:
                    future.result()  # The result itself is None
                    logger.info(f"Topic '{topic_name}' created successfully")
                except TopicAlreadyExistsError:
                    logger.info(f"Topic '{topic_name}' already exists")
                except Exception as e:
                    logger.error(f"Failed to create topic '{topic_name}': {str(e)}")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error creating topics: {str(e)}")
            return False
    
    def delete_topics(self, topic_names: List[str]) -> bool:
        """Delete Kafka topics"""
        try:
            fs = self.admin_client.delete_topics(topics=topic_names, timeout_ms=30000)
            
            # Wait for deletion to complete
            for topic_name, future in fs.items():
                try:
                    future.result()
                    logger.info(f"Topic '{topic_name}' deleted successfully")
                except Exception as e:
                    logger.error(f"Failed to delete topic '{topic_name}': {str(e)}")
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error deleting topics: {str(e)}")
            return False
    
    def list_topics(self) -> Dict[str, Any]:
        """List all Kafka topics"""
        try:
            metadata = self.admin_client.describe_topics()
            
            topics_info = {}
            for topic_name, topic_metadata in metadata.items():
                topics_info[topic_name] = {
                    'partitions': len(topic_metadata.partitions),
                    'partition_info': [
                        {
                            'partition': p.partition,
                            'leader': p.leader,
                            'replicas': p.replicas,
                            'isr': p.isr
                        }
                        for p in topic_metadata.partitions.values()
                    ]
                }
            
            return topics_info
            
        except Exception as e:
            logger.error(f"Error listing topics: {str(e)}")
            return {}
    
    def get_topic_config(self, topic_name: str) -> Dict[str, str]:
        """Get configuration for a specific topic"""
        try:
            resource = ConfigResource(ConfigResourceType.TOPIC, topic_name)
            configs = self.admin_client.describe_configs(config_resources=[resource])
            
            topic_config = {}
            for resource, config_response in configs.items():
                if config_response.error_code == 0:  # No error
                    for config_entry in config_response.configs:
                        topic_config[config_entry.name] = config_entry.value
                else:
                    logger.error(f"Error getting config for topic {topic_name}: {config_response.error_message}")
            
            return topic_config
            
        except Exception as e:
            logger.error(f"Error getting topic config: {str(e)}")
            return {}
    
    def wait_for_kafka(self, timeout: int = 60) -> bool:
        """Wait for Kafka to be available"""
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            try:
                # Try to list topics as a health check
                self.admin_client.list_topics(timeout_ms=5000)
                logger.info("Kafka is available")
                return True
            except Exception as e:
                logger.debug(f"Waiting for Kafka... ({str(e)})")
                time.sleep(2)
        
        logger.error(f"Kafka not available after {timeout} seconds")
        return False
    
    def get_consumer_groups(self) -> List[str]:
        """Get list of consumer groups"""
        try:
            groups = self.admin_client.list_consumer_groups()
            return [group.group_id for group in groups[0]]
        except Exception as e:
            logger.error(f"Error getting consumer groups: {str(e)}")
            return []
    
    def close(self):
        """Close the admin client"""
        if self.admin_client:
            self.admin_client.close()

def setup_streaming_topics():
    """Setup all required topics for the streaming system"""
    admin = KafkaAdmin()
    
    # Wait for Kafka to be available
    if not admin.wait_for_kafka():
        logger.error("Kafka not available, cannot setup topics")
        return False
    
    # Define topics configuration
    topics_config = [
        {
            'name': 'user_activity',
            'partitions': 6,
            'replication_factor': 1,
            'configs': {
                'retention.ms': '604800000',  # 7 days
                'compression.type': 'gzip'
            }
        },
        {
            'name': 'recommendation_clicks',
            'partitions': 3,
            'replication_factor': 1,
            'configs': {
                'retention.ms': '2592000000',  # 30 days
                'compression.type': 'gzip'
            }
        },
        {
            'name': 'content_uploads',
            'partitions': 3,
            'replication_factor': 1,
            'configs': {
                'retention.ms': '2592000000',  # 30 days
                'compression.type': 'gzip'
            }
        },
        {
            'name': 'search_events',
            'partitions': 3,
            'replication_factor': 1,
            'configs': {
                'retention.ms': '604800000',  # 7 days
                'compression.type': 'gzip'
            }
        },
        {
            'name': 'model_training_triggers',
            'partitions': 1,
            'replication_factor': 1,
            'configs': {
                'retention.ms': '86400000',  # 1 day
                'compression.type': 'gzip'
            }
        }
    ]
    
    # Create topics
    success = admin.create_topics(topics_config)
    
    if success:
        logger.info("All streaming topics created successfully")
        
        # List created topics
        topics = admin.list_topics()
        logger.info(f"Available topics: {list(topics.keys())}")
    else:
        logger.error("Failed to create some topics")
    
    admin.close()
    return success

def main():
    """Main function for topic setup"""
    setup_streaming_topics()

if __name__ == "__main__":
    main()
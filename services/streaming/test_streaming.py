"""
Test Script for Kafka Streaming System
Tests event publishing and consumption
"""

import asyncio
import logging
import time
import random
from datetime import datetime
from typing import List
import uuid

from kafka_producer import get_event_producer
from kafka_consumer import EventConsumer
from event_store import get_event_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StreamingSystemTester:
    """Test suite for streaming system"""
    
    def __init__(self):
        self.producer = None
        self.event_store = None
        self.test_results = {}
    
    def setup(self):
        """Setup test environment"""
        try:
            self.producer = get_event_producer()
            self.event_store = get_event_store()
            logger.info("Test environment setup completed")
            return True
        except Exception as e:
            logger.error(f"Failed to setup test environment: {str(e)}")
            return False
    
    def test_user_activity_events(self, count: int = 10) -> bool:
        """Test user activity event publishing"""
        logger.info(f"Testing {count} user activity events...")
        
        success_count = 0
        activities = ['page_view', 'item_interaction', 'search', 'content_view', 'session_start']
        
        for i in range(count):
            user_id = f"test_user_{random.randint(1, 100)}"
            activity_type = random.choice(activities)
            
            details = {
                'page_url': f'/page/{random.randint(1, 1000)}',
                'duration_seconds': random.randint(10, 300),
                'item_id': f'item_{random.randint(1, 500)}',
                'test_event': True,
                'test_timestamp': datetime.now().isoformat()
            }
            
            success = self.producer.publish_user_activity(
                user_id=user_id,
                activity_type=activity_type,
                details=details,
                session_id=f"session_{random.randint(1, 50)}"
            )
            
            if success:
                success_count += 1
            
            time.sleep(0.1)  # Small delay between events
        
        success_rate = success_count / count
        self.test_results['user_activity'] = {
            'total': count,
            'success': success_count,
            'success_rate': success_rate
        }
        
        logger.info(f"User activity events: {success_count}/{count} successful ({success_rate:.1%})")
        return success_rate > 0.8
    
    def test_recommendation_click_events(self, count: int = 5) -> bool:
        """Test recommendation click event publishing"""
        logger.info(f"Testing {count} recommendation click events...")
        
        success_count = 0
        
        for i in range(count):
            user_id = f"test_user_{random.randint(1, 100)}"
            recommendation_id = f"rec_{uuid.uuid4().hex[:8]}"
            item_id = f"item_{random.randint(1, 500)}"
            position = random.randint(0, 10)
            
            context = {
                'page_url': '/recommendations',
                'recommendation_type': random.choice(['collaborative', 'content_based', 'hybrid']),
                'algorithm': random.choice(['matrix_factorization', 'deep_learning', 'knn']),
                'test_event': True
            }
            
            success = self.producer.publish_recommendation_click(
                user_id=user_id,
                recommendation_id=recommendation_id,
                item_id=item_id,
                position=position,
                context=context,
                session_id=f"session_{random.randint(1, 50)}"
            )
            
            if success:
                success_count += 1
            
            time.sleep(0.1)
        
        success_rate = success_count / count
        self.test_results['recommendation_clicks'] = {
            'total': count,
            'success': success_count,
            'success_rate': success_rate
        }
        
        logger.info(f"Recommendation click events: {success_count}/{count} successful ({success_rate:.1%})")
        return success_rate > 0.8
    
    def test_content_upload_events(self, count: int = 3) -> bool:
        """Test content upload event publishing"""
        logger.info(f"Testing {count} content upload events...")
        
        success_count = 0
        content_types = ['image', 'video', 'audio', 'text', 'document']
        
        for i in range(count):
            user_id = f"test_user_{random.randint(1, 100)}"
            content_id = f"content_{uuid.uuid4().hex[:8]}"
            content_type = random.choice(content_types)
            
            content_metadata = {
                'file_size': random.randint(1000, 10000000),
                'file_name': f'test_file_{i}.{content_type}',
                'upload_source': 'test_client',
                'content_length': random.randint(100, 5000),
                'test_event': True
            }
            
            success = self.producer.publish_content_upload(
                user_id=user_id,
                content_id=content_id,
                content_type=content_type,
                content_metadata=content_metadata,
                session_id=f"session_{random.randint(1, 50)}"
            )
            
            if success:
                success_count += 1
            
            time.sleep(0.1)
        
        success_rate = success_count / count
        self.test_results['content_uploads'] = {
            'total': count,
            'success': success_count,
            'success_rate': success_rate
        }
        
        logger.info(f"Content upload events: {success_count}/{count} successful ({success_rate:.1%})")
        return success_rate > 0.8
    
    def test_search_events(self, count: int = 5) -> bool:
        """Test search event publishing"""
        logger.info(f"Testing {count} search events...")
        
        success_count = 0
        queries = ['machine learning', 'python tutorial', 'data science', 'recommendation system', 'kafka streaming']
        search_types = ['text', 'semantic', 'hybrid', 'vector']
        
        for i in range(count):
            user_id = f"test_user_{random.randint(1, 100)}"
            query = random.choice(queries)
            search_type = random.choice(search_types)
            results_count = random.randint(0, 100)
            
            filters = {
                'category': random.choice(['tech', 'science', 'education']),
                'date_range': '30d',
                'test_event': True
            }
            
            success = self.producer.publish_search_event(
                user_id=user_id,
                query=query,
                results_count=results_count,
                search_type=search_type,
                filters=filters,
                session_id=f"session_{random.randint(1, 50)}"
            )
            
            if success:
                success_count += 1
            
            time.sleep(0.1)
        
        success_rate = success_count / count
        self.test_results['search_events'] = {
            'total': count,
            'success': success_count,
            'success_rate': success_rate
        }
        
        logger.info(f"Search events: {success_count}/{count} successful ({success_rate:.1%})")
        return success_rate > 0.8
    
    def test_event_storage(self) -> bool:
        """Test event storage in PostgreSQL"""
        logger.info("Testing event storage...")
        
        try:
            # Wait a bit for events to be processed
            time.sleep(5)
            
            # Get event statistics
            stats = self.event_store.get_event_statistics()
            
            if stats:
                logger.info(f"Event storage stats: {stats}")
                
                # Check if we have events in the database
                total_events = sum(stats.get('total_events_by_type', {}).values())
                
                if total_events > 0:
                    logger.info(f"Found {total_events} events in database")
                    self.test_results['event_storage'] = {
                        'success': True,
                        'total_events': total_events,
                        'stats': stats
                    }
                    return True
                else:
                    logger.warning("No events found in database")
                    self.test_results['event_storage'] = {
                        'success': False,
                        'error': 'No events found'
                    }
                    return False
            else:
                logger.error("Failed to get event statistics")
                self.test_results['event_storage'] = {
                    'success': False,
                    'error': 'Failed to get statistics'
                }
                return False
                
        except Exception as e:
            logger.error(f"Error testing event storage: {str(e)}")
            self.test_results['event_storage'] = {
                'success': False,
                'error': str(e)
            }
            return False
    
    def test_consumer_functionality(self) -> bool:
        """Test basic consumer functionality"""
        logger.info("Testing consumer functionality...")
        
        try:
            # Create a simple consumer for testing
            consumer = EventConsumer(group_id="test_consumer")
            
            # Test event handler
            received_events = []
            
            def test_handler(event):
                received_events.append(event)
                logger.info(f"Test consumer received event: {event.get('event_type')}")
            
            consumer.register_handler('user_activity', test_handler)
            
            # Start consumer in a separate thread for a short time
            import threading
            
            def consume_for_test():
                consumer.start_consuming(['user_activity'])
            
            consumer_thread = threading.Thread(target=consume_for_test, daemon=True)
            consumer_thread.start()
            
            # Publish a test event
            test_success = self.producer.publish_user_activity(
                user_id="test_consumer_user",
                activity_type="test_consumer_activity",
                details={"test": "consumer_test"},
                session_id="test_consumer_session"
            )
            
            # Wait a bit for consumption
            time.sleep(3)
            
            # Stop consumer
            consumer.stop()
            
            self.test_results['consumer_functionality'] = {
                'success': test_success and len(received_events) > 0,
                'events_received': len(received_events),
                'publish_success': test_success
            }
            
            logger.info(f"Consumer test: Published={test_success}, Received={len(received_events)} events")
            return test_success
            
        except Exception as e:
            logger.error(f"Error testing consumer functionality: {str(e)}")
            self.test_results['consumer_functionality'] = {
                'success': False,
                'error': str(e)
            }
            return False
    
    def run_all_tests(self) -> bool:
        """Run all streaming system tests"""
        logger.info("Starting comprehensive streaming system tests...")
        
        if not self.setup():
            logger.error("Failed to setup test environment")
            return False
        
        test_methods = [
            ('User Activity Events', self.test_user_activity_events),
            ('Recommendation Click Events', self.test_recommendation_click_events),
            ('Content Upload Events', self.test_content_upload_events),
            ('Search Events', self.test_search_events),
            ('Event Storage', self.test_event_storage),
            ('Consumer Functionality', self.test_consumer_functionality)
        ]
        
        passed_tests = 0
        total_tests = len(test_methods)
        
        for test_name, test_method in test_methods:
            logger.info(f"\n--- Running {test_name} Test ---")
            try:
                if test_method():
                    logger.info(f"✅ {test_name}: PASSED")
                    passed_tests += 1
                else:
                    logger.error(f"❌ {test_name}: FAILED")
            except Exception as e:
                logger.error(f"❌ {test_name}: ERROR - {str(e)}")
        
        # Print summary
        logger.info(f"\n{'='*50}")
        logger.info(f"TEST SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Passed: {passed_tests}/{total_tests}")
        logger.info(f"Success Rate: {passed_tests/total_tests:.1%}")
        
        # Print detailed results
        logger.info(f"\nDetailed Results:")
        for test_name, results in self.test_results.items():
            logger.info(f"  {test_name}: {results}")
        
        return passed_tests == total_tests
    
    def cleanup(self):
        """Cleanup test resources"""
        if self.producer:
            self.producer.close()
        logger.info("Test cleanup completed")

def main():
    """Main test function"""
    tester = StreamingSystemTester()
    
    try:
        success = tester.run_all_tests()
        
        if success:
            logger.info("🎉 All tests passed! Streaming system is working correctly.")
            exit(0)
        else:
            logger.error("❌ Some tests failed. Check the logs above for details.")
            exit(1)
            
    except KeyboardInterrupt:
        logger.info("Tests interrupted by user")
        exit(1)
    except Exception as e:
        logger.error(f"Test execution failed: {str(e)}")
        exit(1)
    finally:
        tester.cleanup()

if __name__ == "__main__":
    main()
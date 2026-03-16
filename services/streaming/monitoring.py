"""
Streaming System Monitoring
Health checks and metrics for Kafka streaming system
"""

import logging
import time
from datetime import datetime, timedelta
from typing import Dict, Any, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import asyncio
import uvicorn

from kafka_admin import KafkaAdmin
from event_store import get_event_store
from kafka_producer import get_event_producer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app for monitoring endpoints
app = FastAPI(title="Streaming System Monitor", version="1.0.0")

class HealthStatus(BaseModel):
    service: str
    status: str
    timestamp: str
    details: Dict[str, Any] = {}

class SystemMetrics(BaseModel):
    kafka_status: str
    database_status: str
    producer_status: str
    topics: List[str]
    event_counts: Dict[str, int]
    timestamp: str

class StreamingMonitor:
    """Monitor for streaming system components"""
    
    def __init__(self):
        self.kafka_admin = None
        self.event_store = None
        self.event_producer = None
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize monitoring components"""
        try:
            self.kafka_admin = KafkaAdmin()
            logger.info("Kafka admin initialized for monitoring")
        except Exception as e:
            logger.error(f"Failed to initialize Kafka admin: {str(e)}")
        
        try:
            self.event_store = get_event_store()
            logger.info("Event store initialized for monitoring")
        except Exception as e:
            logger.error(f"Failed to initialize event store: {str(e)}")
        
        try:
            self.event_producer = get_event_producer()
            logger.info("Event producer initialized for monitoring")
        except Exception as e:
            logger.error(f"Failed to initialize event producer: {str(e)}")
    
    def check_kafka_health(self) -> HealthStatus:
        """Check Kafka cluster health"""
        try:
            if not self.kafka_admin:
                return HealthStatus(
                    service="kafka",
                    status="unhealthy",
                    timestamp=datetime.now().isoformat(),
                    details={"error": "Admin client not initialized"}
                )
            
            # Try to list topics as health check
            topics = self.kafka_admin.list_topics()
            
            return HealthStatus(
                service="kafka",
                status="healthy",
                timestamp=datetime.now().isoformat(),
                details={
                    "topics_count": len(topics),
                    "topics": list(topics.keys())
                }
            )
            
        except Exception as e:
            return HealthStatus(
                service="kafka",
                status="unhealthy",
                timestamp=datetime.now().isoformat(),
                details={"error": str(e)}
            )
    
    def check_database_health(self) -> HealthStatus:
        """Check PostgreSQL database health"""
        try:
            if not self.event_store:
                return HealthStatus(
                    service="database",
                    status="unhealthy",
                    timestamp=datetime.now().isoformat(),
                    details={"error": "Event store not initialized"}
                )
            
            # Try to get event statistics as health check
            stats = self.event_store.get_event_statistics()
            
            return HealthStatus(
                service="database",
                status="healthy",
                timestamp=datetime.now().isoformat(),
                details=stats
            )
            
        except Exception as e:
            return HealthStatus(
                service="database",
                status="unhealthy",
                timestamp=datetime.now().isoformat(),
                details={"error": str(e)}
            )
    
    def check_producer_health(self) -> HealthStatus:
        """Check Kafka producer health"""
        try:
            if not self.event_producer:
                return HealthStatus(
                    service="producer",
                    status="unhealthy",
                    timestamp=datetime.now().isoformat(),
                    details={"error": "Event producer not initialized"}
                )
            
            # Producer is healthy if it's initialized
            # Could add more sophisticated checks here
            return HealthStatus(
                service="producer",
                status="healthy",
                timestamp=datetime.now().isoformat(),
                details={"bootstrap_servers": self.event_producer.bootstrap_servers}
            )
            
        except Exception as e:
            return HealthStatus(
                service="producer",
                status="unhealthy",
                timestamp=datetime.now().isoformat(),
                details={"error": str(e)}
            )
    
    def get_system_metrics(self) -> SystemMetrics:
        """Get comprehensive system metrics"""
        kafka_health = self.check_kafka_health()
        db_health = self.check_database_health()
        producer_health = self.check_producer_health()
        
        # Get topic list
        topics = []
        if kafka_health.status == "healthy":
            topics = kafka_health.details.get("topics", [])
        
        # Get event counts
        event_counts = {}
        if db_health.status == "healthy":
            event_counts = db_health.details.get("total_events_by_type", {})
        
        return SystemMetrics(
            kafka_status=kafka_health.status,
            database_status=db_health.status,
            producer_status=producer_health.status,
            topics=topics,
            event_counts=event_counts,
            timestamp=datetime.now().isoformat()
        )

# Global monitor instance
monitor = StreamingMonitor()

@app.get("/health")
async def health_check():
    """Overall system health check"""
    kafka_health = monitor.check_kafka_health()
    db_health = monitor.check_database_health()
    producer_health = monitor.check_producer_health()
    
    overall_status = "healthy"
    if any(h.status != "healthy" for h in [kafka_health, db_health, producer_health]):
        overall_status = "degraded"
    
    return {
        "status": overall_status,
        "timestamp": datetime.now().isoformat(),
        "components": {
            "kafka": kafka_health.dict(),
            "database": db_health.dict(),
            "producer": producer_health.dict()
        }
    }

@app.get("/health/kafka")
async def kafka_health():
    """Kafka-specific health check"""
    return monitor.check_kafka_health().dict()

@app.get("/health/database")
async def database_health():
    """Database-specific health check"""
    return monitor.check_database_health().dict()

@app.get("/health/producer")
async def producer_health():
    """Producer-specific health check"""
    return monitor.check_producer_health().dict()

@app.get("/metrics")
async def system_metrics():
    """Get system metrics"""
    return monitor.get_system_metrics().dict()

@app.get("/topics")
async def list_topics():
    """List all Kafka topics"""
    try:
        if not monitor.kafka_admin:
            raise HTTPException(status_code=503, detail="Kafka admin not available")
        
        topics = monitor.kafka_admin.list_topics()
        return {
            "topics": topics,
            "count": len(topics),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/topics/{topic_name}")
async def topic_details(topic_name: str):
    """Get details for a specific topic"""
    try:
        if not monitor.kafka_admin:
            raise HTTPException(status_code=503, detail="Kafka admin not available")
        
        topics = monitor.kafka_admin.list_topics()
        if topic_name not in topics:
            raise HTTPException(status_code=404, detail=f"Topic {topic_name} not found")
        
        config = monitor.kafka_admin.get_topic_config(topic_name)
        
        return {
            "topic": topic_name,
            "info": topics[topic_name],
            "config": config,
            "timestamp": datetime.now().isoformat()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/events/stats")
async def event_statistics():
    """Get event statistics from database"""
    try:
        if not monitor.event_store:
            raise HTTPException(status_code=503, detail="Event store not available")
        
        stats = monitor.event_store.get_event_statistics()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/events/recent")
async def recent_events(event_type: str = None, limit: int = 100):
    """Get recent events"""
    try:
        if not monitor.event_store:
            raise HTTPException(status_code=503, detail="Event store not available")
        
        events = monitor.event_store.get_events(
            event_type=event_type,
            limit=min(limit, 1000)  # Cap at 1000
        )
        
        return {
            "events": events,
            "count": len(events),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/test/event")
async def test_event_publishing():
    """Test event publishing"""
    try:
        if not monitor.event_producer:
            raise HTTPException(status_code=503, detail="Event producer not available")
        
        # Publish a test event
        success = monitor.event_producer.publish_user_activity(
            user_id="test_user",
            activity_type="test_activity",
            details={"test": True, "timestamp": datetime.now().isoformat()},
            session_id="test_session"
        )
        
        return {
            "success": success,
            "message": "Test event published" if success else "Failed to publish test event",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/consumer-groups")
async def consumer_groups():
    """Get consumer groups"""
    try:
        if not monitor.kafka_admin:
            raise HTTPException(status_code=503, detail="Kafka admin not available")
        
        groups = monitor.kafka_admin.get_consumer_groups()
        return {
            "consumer_groups": groups,
            "count": len(groups),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def run_monitoring_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the monitoring server"""
    logger.info(f"Starting streaming system monitor on {host}:{port}")
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    run_monitoring_server()
"""
Event Store for PostgreSQL
Handles storing and retrieving events from PostgreSQL database
"""

import logging
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
import pandas as pd
from contextlib import contextmanager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EventStore:
    """PostgreSQL-based event store"""
    
    def __init__(self, connection_string: str):
        self.connection_string = connection_string
        self.init_tables()
    
    @contextmanager
    def get_connection(self):
        """Get database connection with context manager"""
        conn = None
        try:
            conn = psycopg2.connect(self.connection_string)
            yield conn
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Database error: {str(e)}")
            raise
        finally:
            if conn:
                conn.close()
    
    def init_tables(self):
        """Initialize database tables for event storage"""
        create_tables_sql = """
        -- Main events table
        CREATE TABLE IF NOT EXISTS events (
            id SERIAL PRIMARY KEY,
            event_id VARCHAR(255) UNIQUE NOT NULL,
            event_type VARCHAR(100) NOT NULL,
            user_id VARCHAR(255),
            session_id VARCHAR(255),
            timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
            data JSONB NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        
        -- User activity events
        CREATE TABLE IF NOT EXISTS user_activity_events (
            id SERIAL PRIMARY KEY,
            event_id VARCHAR(255) REFERENCES events(event_id),
            user_id VARCHAR(255) NOT NULL,
            session_id VARCHAR(255),
            activity_type VARCHAR(100) NOT NULL,
            details JSONB,
            timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Recommendation click events
        CREATE TABLE IF NOT EXISTS recommendation_click_events (
            id SERIAL PRIMARY KEY,
            event_id VARCHAR(255) REFERENCES events(event_id),
            user_id VARCHAR(255) NOT NULL,
            session_id VARCHAR(255),
            recommendation_id VARCHAR(255) NOT NULL,
            item_id VARCHAR(255) NOT NULL,
            position INTEGER,
            context JSONB,
            timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Content upload events
        CREATE TABLE IF NOT EXISTS content_upload_events (
            id SERIAL PRIMARY KEY,
            event_id VARCHAR(255) REFERENCES events(event_id),
            user_id VARCHAR(255) NOT NULL,
            session_id VARCHAR(255),
            content_id VARCHAR(255) NOT NULL,
            content_type VARCHAR(100) NOT NULL,
            content_metadata JSONB,
            timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Search events
        CREATE TABLE IF NOT EXISTS search_events (
            id SERIAL PRIMARY KEY,
            event_id VARCHAR(255) REFERENCES events(event_id),
            user_id VARCHAR(255) NOT NULL,
            session_id VARCHAR(255),
            query TEXT NOT NULL,
            results_count INTEGER,
            search_type VARCHAR(100),
            filters JSONB,
            timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
            created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
        );
        
        -- Indexes for better query performance
        CREATE INDEX IF NOT EXISTS idx_events_event_type ON events(event_type);
        CREATE INDEX IF NOT EXISTS idx_events_user_id ON events(user_id);
        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_user_activity_user_id ON user_activity_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_user_activity_timestamp ON user_activity_events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_recommendation_clicks_user_id ON recommendation_click_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_recommendation_clicks_timestamp ON recommendation_click_events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_content_uploads_user_id ON content_upload_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_content_uploads_timestamp ON content_upload_events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_search_events_user_id ON search_events(user_id);
        CREATE INDEX IF NOT EXISTS idx_search_events_timestamp ON search_events(timestamp);
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(create_tables_sql)
                    conn.commit()
            logger.info("Event store tables initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize tables: {str(e)}")
            raise
    
    def store_event(self, event: Dict[str, Any]) -> bool:
        """Store a single event in the database"""
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    # Insert into main events table
                    cursor.execute("""
                        INSERT INTO events (event_id, event_type, user_id, session_id, timestamp, data)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (event_id) DO NOTHING
                    """, (
                        event['event_id'],
                        event['event_type'],
                        event.get('user_id'),
                        event.get('session_id'),
                        event['timestamp'],
                        json.dumps(event)
                    ))
                    
                    # Insert into specific event table based on type
                    if event['event_type'] == 'user_activity':
                        self._store_user_activity_event(cursor, event)
                    elif event['event_type'] == 'recommendation_click':
                        self._store_recommendation_click_event(cursor, event)
                    elif event['event_type'] == 'content_upload':
                        self._store_content_upload_event(cursor, event)
                    elif event['event_type'] == 'search_event':
                        self._store_search_event(cursor, event)
                    
                    conn.commit()
            
            logger.debug(f"Stored event: {event['event_id']}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to store event: {str(e)}")
            return False
    
    def _store_user_activity_event(self, cursor, event: Dict[str, Any]):
        """Store user activity event in specific table"""
        cursor.execute("""
            INSERT INTO user_activity_events 
            (event_id, user_id, session_id, activity_type, details, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (
            event['event_id'],
            event['user_id'],
            event.get('session_id'),
            event['activity_type'],
            json.dumps(event.get('details', {})),
            event['timestamp']
        ))
    
    def _store_recommendation_click_event(self, cursor, event: Dict[str, Any]):
        """Store recommendation click event in specific table"""
        cursor.execute("""
            INSERT INTO recommendation_click_events 
            (event_id, user_id, session_id, recommendation_id, item_id, position, context, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            event['event_id'],
            event['user_id'],
            event.get('session_id'),
            event['recommendation_id'],
            event['item_id'],
            event.get('position'),
            json.dumps(event.get('context', {})),
            event['timestamp']
        ))
    
    def _store_content_upload_event(self, cursor, event: Dict[str, Any]):
        """Store content upload event in specific table"""
        cursor.execute("""
            INSERT INTO content_upload_events 
            (event_id, user_id, session_id, content_id, content_type, content_metadata, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (
            event['event_id'],
            event['user_id'],
            event.get('session_id'),
            event['content_id'],
            event['content_type'],
            json.dumps(event.get('content_metadata', {})),
            event['timestamp']
        ))
    
    def _store_search_event(self, cursor, event: Dict[str, Any]):
        """Store search event in specific table"""
        cursor.execute("""
            INSERT INTO search_events 
            (event_id, user_id, session_id, query, results_count, search_type, filters, timestamp)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            event['event_id'],
            event['user_id'],
            event.get('session_id'),
            event['query'],
            event.get('results_count'),
            event.get('search_type'),
            json.dumps(event.get('filters', {})),
            event['timestamp']
        ))
    
    def store_events_batch(self, events: List[Dict[str, Any]]) -> int:
        """Store multiple events in batch"""
        stored_count = 0
        
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cursor:
                    # Prepare data for batch insert
                    events_data = [
                        (
                            event['event_id'],
                            event['event_type'],
                            event.get('user_id'),
                            event.get('session_id'),
                            event['timestamp'],
                            json.dumps(event)
                        )
                        for event in events
                    ]
                    
                    # Batch insert into main events table
                    execute_values(
                        cursor,
                        """
                        INSERT INTO events (event_id, event_type, user_id, session_id, timestamp, data)
                        VALUES %s ON CONFLICT (event_id) DO NOTHING
                        """,
                        events_data
                    )
                    
                    # Insert into specific tables
                    for event in events:
                        if event['event_type'] == 'user_activity':
                            self._store_user_activity_event(cursor, event)
                        elif event['event_type'] == 'recommendation_click':
                            self._store_recommendation_click_event(cursor, event)
                        elif event['event_type'] == 'content_upload':
                            self._store_content_upload_event(cursor, event)
                        elif event['event_type'] == 'search_event':
                            self._store_search_event(cursor, event)
                    
                    conn.commit()
                    stored_count = len(events)
            
            logger.info(f"Stored {stored_count} events in batch")
            return stored_count
            
        except Exception as e:
            logger.error(f"Failed to store events batch: {str(e)}")
            return 0
    
    def get_events(self, event_type: str = None, user_id: str = None,
                   start_time: datetime = None, end_time: datetime = None,
                   limit: int = 1000) -> List[Dict[str, Any]]:
        """Retrieve events with optional filters"""
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    # Build query with filters
                    where_conditions = []
                    params = []
                    
                    if event_type:
                        where_conditions.append("event_type = %s")
                        params.append(event_type)
                    
                    if user_id:
                        where_conditions.append("user_id = %s")
                        params.append(user_id)
                    
                    if start_time:
                        where_conditions.append("timestamp >= %s")
                        params.append(start_time)
                    
                    if end_time:
                        where_conditions.append("timestamp <= %s")
                        params.append(end_time)
                    
                    where_clause = ""
                    if where_conditions:
                        where_clause = "WHERE " + " AND ".join(where_conditions)
                    
                    query = f"""
                        SELECT * FROM events 
                        {where_clause}
                        ORDER BY timestamp DESC 
                        LIMIT %s
                    """
                    params.append(limit)
                    
                    cursor.execute(query, params)
                    events = cursor.fetchall()
                    
                    return [dict(event) for event in events]
                    
        except Exception as e:
            logger.error(f"Failed to retrieve events: {str(e)}")
            return []
    
    def get_user_activity_for_training(self, days_back: int = 30) -> pd.DataFrame:
        """Get user activity data for model training"""
        try:
            with self.get_connection() as conn:
                query = """
                    SELECT 
                        user_id,
                        activity_type,
                        details,
                        timestamp,
                        DATE(timestamp) as activity_date
                    FROM user_activity_events 
                    WHERE timestamp >= %s
                    ORDER BY timestamp DESC
                """
                
                start_date = datetime.now() - timedelta(days=days_back)
                df = pd.read_sql_query(query, conn, params=[start_date])
                
                logger.info(f"Retrieved {len(df)} user activity records for training")
                return df
                
        except Exception as e:
            logger.error(f"Failed to get user activity data: {str(e)}")
            return pd.DataFrame()
    
    def get_recommendation_feedback_for_training(self, days_back: int = 30) -> pd.DataFrame:
        """Get recommendation click data for model training"""
        try:
            with self.get_connection() as conn:
                query = """
                    SELECT 
                        user_id,
                        recommendation_id,
                        item_id,
                        position,
                        context,
                        timestamp,
                        DATE(timestamp) as click_date
                    FROM recommendation_click_events 
                    WHERE timestamp >= %s
                    ORDER BY timestamp DESC
                """
                
                start_date = datetime.now() - timedelta(days=days_back)
                df = pd.read_sql_query(query, conn, params=[start_date])
                
                logger.info(f"Retrieved {len(df)} recommendation click records for training")
                return df
                
        except Exception as e:
            logger.error(f"Failed to get recommendation feedback data: {str(e)}")
            return pd.DataFrame()
    
    def get_event_statistics(self) -> Dict[str, Any]:
        """Get event statistics for monitoring"""
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                    # Total events by type
                    cursor.execute("""
                        SELECT event_type, COUNT(*) as count 
                        FROM events 
                        GROUP BY event_type
                    """)
                    event_counts = dict(cursor.fetchall())
                    
                    # Events in last 24 hours
                    cursor.execute("""
                        SELECT COUNT(*) as count 
                        FROM events 
                        WHERE timestamp >= %s
                    """, [datetime.now() - timedelta(hours=24)])
                    recent_events = cursor.fetchone()['count']
                    
                    # Unique users in last 24 hours
                    cursor.execute("""
                        SELECT COUNT(DISTINCT user_id) as count 
                        FROM events 
                        WHERE timestamp >= %s AND user_id IS NOT NULL
                    """, [datetime.now() - timedelta(hours=24)])
                    active_users = cursor.fetchone()['count']
                    
                    return {
                        'total_events_by_type': event_counts,
                        'events_last_24h': recent_events,
                        'active_users_last_24h': active_users,
                        'timestamp': datetime.now().isoformat()
                    }
                    
        except Exception as e:
            logger.error(f"Failed to get event statistics: {str(e)}")
            return {}

# Global event store instance
_event_store_instance = None

def get_event_store(connection_string: str = None) -> EventStore:
    """Get singleton event store instance"""
    global _event_store_instance
    if _event_store_instance is None:
        if not connection_string:
            connection_string = "postgresql://postgres:postgres@postgres:5432/events"
        _event_store_instance = EventStore(connection_string)
    return _event_store_instance
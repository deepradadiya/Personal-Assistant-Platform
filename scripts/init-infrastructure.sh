#!/bin/bash

# AI Platform - Infrastructure Initialization Script
# Initializes databases, creates tables, and sets up initial data

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}AI Platform - Infrastructure Init${NC}"
echo -e "${GREEN}========================================${NC}"

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Wait for PostgreSQL to be ready
echo -e "${BLUE}Waiting for PostgreSQL...${NC}"
until docker-compose -f docker-compose.prod.yml exec -T postgres pg_isready -U ${POSTGRES_USER:-admin} > /dev/null 2>&1; do
    echo -e "${YELLOW}PostgreSQL is unavailable - sleeping${NC}"
    sleep 2
done
echo -e "${GREEN}✓ PostgreSQL is ready${NC}"

# Create database tables
echo -e "${BLUE}Creating database tables...${NC}"
docker-compose -f docker-compose.prod.yml exec -T postgres psql -U ${POSTGRES_USER:-admin} -d ${POSTGRES_DB:-ai_platform} <<-EOSQL
    -- Users table
    CREATE TABLE IF NOT EXISTS users (
        id SERIAL PRIMARY KEY,
        username VARCHAR(255) UNIQUE NOT NULL,
        email VARCHAR(255) UNIQUE NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Content table
    CREATE TABLE IF NOT EXISTS content (
        id SERIAL PRIMARY KEY,
        user_id INTEGER REFERENCES users(id),
        content_type VARCHAR(50) NOT NULL,
        file_path TEXT,
        metadata JSONB,
        embeddings VECTOR(768),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Recommendations table
    CREATE TABLE IF NOT EXISTS recommendations (
        id SERIAL PRIMARY KEY,
        user_id INTEGER REFERENCES users(id),
        item_id INTEGER REFERENCES content(id),
        score FLOAT NOT NULL,
        algorithm VARCHAR(50),
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- User interactions table
    CREATE TABLE IF NOT EXISTS user_interactions (
        id SERIAL PRIMARY KEY,
        user_id INTEGER REFERENCES users(id),
        item_id INTEGER REFERENCES content(id),
        interaction_type VARCHAR(50) NOT NULL,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        metadata JSONB
    );

    -- Search history table
    CREATE TABLE IF NOT EXISTS search_history (
        id SERIAL PRIMARY KEY,
        user_id INTEGER REFERENCES users(id),
        query TEXT NOT NULL,
        search_type VARCHAR(50),
        results_count INTEGER,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );

    -- Events table for streaming
    CREATE TABLE IF NOT EXISTS events (
        id SERIAL PRIMARY KEY,
        event_type VARCHAR(100) NOT NULL,
        event_data JSONB NOT NULL,
        user_id INTEGER,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        processed BOOLEAN DEFAULT FALSE
    );

    -- Create indexes
    CREATE INDEX IF NOT EXISTS idx_content_user_id ON content(user_id);
    CREATE INDEX IF NOT EXISTS idx_content_type ON content(content_type);
    CREATE INDEX IF NOT EXISTS idx_recommendations_user_id ON recommendations(user_id);
    CREATE INDEX IF NOT EXISTS idx_interactions_user_id ON user_interactions(user_id);
    CREATE INDEX IF NOT EXISTS idx_interactions_item_id ON user_interactions(item_id);
    CREATE INDEX IF NOT EXISTS idx_events_type ON events(event_type);
    CREATE INDEX IF NOT EXISTS idx_events_processed ON events(processed);
    CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);

    -- Create vector extension if available
    CREATE EXTENSION IF NOT EXISTS vector;
EOSQL

echo -e "${GREEN}✓ Database tables created${NC}"

# Initialize Elasticsearch indices
echo -e "${BLUE}Initializing Elasticsearch indices...${NC}"
curl -X PUT "localhost:9200/content" -H 'Content-Type: application/json' -d'
{
  "mappings": {
    "properties": {
      "content_id": { "type": "keyword" },
      "title": { "type": "text" },
      "description": { "type": "text" },
      "content_type": { "type": "keyword" },
      "tags": { "type": "keyword" },
      "created_at": { "type": "date" },
      "embeddings": { "type": "dense_vector", "dims": 768 }
    }
  }
}' 2>/dev/null || echo -e "${YELLOW}Elasticsearch index may already exist${NC}"

echo -e "${GREEN}✓ Elasticsearch indices initialized${NC}"

# Create Kafka topics
echo -e "${BLUE}Creating Kafka topics...${NC}"
docker-compose -f docker-compose.prod.yml exec -T kafka kafka-topics --create --if-not-exists --bootstrap-server localhost:9092 --topic user_activity --partitions 3 --replication-factor 1
docker-compose -f docker-compose.prod.yml exec -T kafka kafka-topics --create --if-not-exists --bootstrap-server localhost:9092 --topic recommendation_clicks --partitions 3 --replication-factor 1
docker-compose -f docker-compose.prod.yml exec -T kafka kafka-topics --create --if-not-exists --bootstrap-server localhost:9092 --topic content_uploads --partitions 3 --replication-factor 1
docker-compose -f docker-compose.prod.yml exec -T kafka kafka-topics --create --if-not-exists --bootstrap-server localhost:9092 --topic search_events --partitions 3 --replication-factor 1

echo -e "${GREEN}✓ Kafka topics created${NC}"

# Insert sample data
echo -e "${BLUE}Inserting sample data...${NC}"
docker-compose -f docker-compose.prod.yml exec -T postgres psql -U ${POSTGRES_USER:-admin} -d ${POSTGRES_DB:-ai_platform} <<-EOSQL
    -- Insert sample users
    INSERT INTO users (username, email) VALUES 
        ('demo_user', 'demo@example.com'),
        ('test_user', 'test@example.com')
    ON CONFLICT (username) DO NOTHING;
EOSQL

echo -e "${GREEN}✓ Sample data inserted${NC}"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Infrastructure Initialization Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Database: Ready"
echo "Elasticsearch: Ready"
echo "Kafka: Ready"
echo ""
echo "You can now start using the platform!"
echo ""
#!/bin/bash

# Kafka Streaming System Setup Script
# Sets up Kafka, creates topics, and starts streaming services

set -e

echo "🚀 Setting up Kafka Streaming System..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker and Docker Compose are available
if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed or not in PATH"
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    print_error "Docker Compose is not installed or not in PATH"
    exit 1
fi

print_status "Starting Kafka infrastructure..."

# Start Kafka and related services
docker-compose -f docker-compose.kafka.yml up -d zookeeper kafka postgres-events

print_status "Waiting for services to be ready..."
sleep 30

# Check if Kafka is ready
print_status "Checking Kafka availability..."
max_attempts=30
attempt=1

while [ $attempt -le $max_attempts ]; do
    if docker exec kafka kafka-topics --bootstrap-server localhost:9092 --list &> /dev/null; then
        print_success "Kafka is ready!"
        break
    else
        print_status "Waiting for Kafka... (attempt $attempt/$max_attempts)"
        sleep 5
        ((attempt++))
    fi
done

if [ $attempt -gt $max_attempts ]; then
    print_error "Kafka failed to start within expected time"
    exit 1
fi

# Setup Kafka topics
print_status "Setting up Kafka topics..."
python3 kafka_admin.py

if [ $? -eq 0 ]; then
    print_success "Kafka topics created successfully"
else
    print_error "Failed to create Kafka topics"
    exit 1
fi

# Start additional services
print_status "Starting Kafka UI and monitoring services..."
docker-compose -f docker-compose.kafka.yml up -d kafka-ui

print_status "Building and starting event processing services..."
docker-compose -f docker-compose.kafka.yml up -d --build event-processor recommendation-consumer

print_status "Waiting for all services to be ready..."
sleep 20

# Verify services are running
print_status "Verifying services..."

services=("zookeeper" "kafka" "postgres-events" "kafka-ui" "event-processor" "recommendation-consumer")
all_healthy=true

for service in "${services[@]}"; do
    if docker-compose -f docker-compose.kafka.yml ps $service | grep -q "Up"; then
        print_success "$service is running"
    else
        print_error "$service is not running"
        all_healthy=false
    fi
done

if [ "$all_healthy" = true ]; then
    print_success "All services are running successfully!"
    
    echo ""
    echo "🌐 Access URLs:"
    echo "  - Kafka UI: http://localhost:8090"
    echo "  - Event Store Database: localhost:5433 (postgres/postgres)"
    echo "  - Monitoring API: http://localhost:8000 (when started)"
    echo ""
    echo "📊 Kafka Topics Created:"
    echo "  - user_activity (6 partitions)"
    echo "  - recommendation_clicks (3 partitions)"
    echo "  - content_uploads (3 partitions)"
    echo "  - search_events (3 partitions)"
    echo "  - model_training_triggers (1 partition)"
    echo ""
    echo "🔧 Next Steps:"
    echo "  1. Update your API Gateway to use the event streaming middleware"
    echo "  2. Configure your recommendation service to consume events"
    echo "  3. Test event publishing with: python3 test_streaming.py"
    echo "  4. Monitor events in Kafka UI: http://localhost:8090"
    echo ""
    echo "📋 Useful Commands:"
    echo "  - View logs: docker-compose -f docker-compose.kafka.yml logs -f [service-name]"
    echo "  - Stop services: docker-compose -f docker-compose.kafka.yml down"
    echo "  - Restart services: docker-compose -f docker-compose.kafka.yml restart [service-name]"
    
else
    print_error "Some services failed to start. Check logs with:"
    echo "docker-compose -f docker-compose.kafka.yml logs"
    exit 1
fi

print_success "Kafka Streaming System setup completed!"
#!/bin/bash

# AI Personal Assistant Platform Setup Script

echo "🚀 Setting up AI Personal Assistant Platform..."

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

if ! command -v docker-compose &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/uploads
mkdir -p data/models
mkdir -p logs
mkdir -p tmp

# Set permissions
chmod 755 data/uploads
chmod 755 data/models
chmod 755 logs
chmod 755 tmp

# Build and start services
echo "🔨 Building and starting services..."
docker-compose up -d --build

# Wait for services to be ready
echo "⏳ Waiting for services to start..."
sleep 30

# Check service health
echo "🏥 Checking service health..."
services=("postgres:5432" "redis:6379" "mlflow:5000")

for service in "${services[@]}"; do
    IFS=':' read -r host port <<< "$service"
    if nc -z localhost $port; then
        echo "✅ $host is running on port $port"
    else
        echo "❌ $host is not responding on port $port"
    fi
done

# Create sample data
echo "📊 Creating sample data..."
docker-compose exec -T postgres psql -U admin -d ai_platform -c "SELECT 1;" > /dev/null 2>&1
if [ $? -eq 0 ]; then
    python data/sample_data.py
    echo "✅ Sample data created"
else
    echo "❌ Database not ready, skipping sample data creation"
fi

# Display service URLs
echo ""
echo "🎉 Setup complete! Services are available at:"
echo "   🌐 Web UI: http://localhost:3000"
echo "   🔌 API Gateway: http://localhost:8000"
echo "   📊 MLflow: http://localhost:5000"
echo "   🗄️  PostgreSQL: localhost:5432"
echo "   🔴 Redis: localhost:6379"
echo ""
echo "📖 API Documentation: http://localhost:8000/docs"
echo ""
echo "To stop services: docker-compose down"
echo "To view logs: docker-compose logs -f [service-name]"
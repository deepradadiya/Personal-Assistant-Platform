#!/bin/bash

# Model Training Script

echo "🤖 Starting model training pipeline..."

# Check if services are running
if ! docker-compose ps | grep -q "Up"; then
    echo "❌ Services are not running. Please run 'docker-compose up -d' first."
    exit 1
fi

# Train recommendation models
echo "📈 Training recommendation models..."
python ml-pipelines/training/recommendation_training.py \
    --database-url "postgresql://admin:password@localhost:5432/ai_platform" \
    --mlflow-uri "http://localhost:5000" \
    --embedding-dim 64 \
    --cf-epochs 50

if [ $? -eq 0 ]; then
    echo "✅ Recommendation model training completed"
else
    echo "❌ Recommendation model training failed"
    exit 1
fi

# Rebuild search index
echo "🔍 Rebuilding search index..."
curl -X POST "http://localhost:8003/index/rebuild" \
    -H "Content-Type: application/json"

if [ $? -eq 0 ]; then
    echo "✅ Search index rebuilt"
else
    echo "❌ Search index rebuild failed"
fi

# Restart recommendation service to load new models
echo "🔄 Restarting recommendation service..."
docker-compose restart recommendation-service

echo "🎉 Model training pipeline completed!"
echo "📊 View training results at: http://localhost:5000"
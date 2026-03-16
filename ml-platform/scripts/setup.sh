#!/bin/bash

# ML Platform Setup Script
# This script sets up the complete ML training platform with Airflow and MLflow

set -e

echo "🚀 Setting up ML Training Platform..."

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p airflow/logs
mkdir -p airflow/plugins
mkdir -p mlflow_data
mkdir -p notebooks
mkdir -p model-serving

# Set permissions
chmod -R 755 airflow/
chmod -R 755 mlflow_data/
chmod -R 755 notebooks/

echo "🐳 Building Docker images..."
docker-compose build

echo "🗄️ Initializing databases..."
# Start databases first
docker-compose up -d postgres airflow-postgres minio

# Wait for databases to be ready
echo "⏳ Waiting for databases to be ready..."
sleep 30

# Create MinIO bucket for MLflow artifacts
echo "🪣 Creating MinIO bucket..."
docker run --rm --network ml-platform_ml-platform \
    minio/mc:latest \
    sh -c "
        mc alias set myminio http://minio:9000 minioadmin minioadmin &&
        mc mb myminio/mlflow --ignore-existing
    "

echo "🎯 Starting MLflow server..."
docker-compose up -d mlflow

# Wait for MLflow to be ready
echo "⏳ Waiting for MLflow to be ready..."
sleep 20

echo "✈️ Starting Airflow services..."
docker-compose up -d airflow-webserver airflow-scheduler airflow-worker

echo "📊 Starting Jupyter notebook..."
docker-compose up -d jupyter

echo "🔧 Starting model serving API..."
docker-compose up -d model-serving

echo "⏳ Waiting for all services to be ready..."
sleep 30

echo "✅ ML Platform setup complete!"
echo ""
echo "🌐 Access URLs:"
echo "  - Airflow UI: http://localhost:8080 (admin/admin)"
echo "  - MLflow UI: http://localhost:5000"
echo "  - Jupyter Lab: http://localhost:8888"
echo "  - Model Serving API: http://localhost:8001"
echo "  - MinIO Console: http://localhost:9001 (minioadmin/minioadmin)"
echo ""
echo "📚 Next steps:"
echo "  1. Access Airflow UI and enable the DAGs"
echo "  2. Open Jupyter Lab to explore the training modules"
echo "  3. Check MLflow UI for experiment tracking"
echo "  4. Use the Model Serving API for predictions"
echo ""
echo "🔍 To check service status:"
echo "  docker-compose ps"
echo ""
echo "📋 To view logs:"
echo "  docker-compose logs -f [service-name]"
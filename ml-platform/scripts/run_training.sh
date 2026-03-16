#!/bin/bash

# Training Pipeline Execution Script
# This script triggers training pipelines and manages model lifecycle

set -e

# Configuration
AIRFLOW_URL="http://localhost:8080"
MLFLOW_URL="http://localhost:5000"
USERNAME="admin"
PASSWORD="admin"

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

# Function to trigger Airflow DAG
trigger_dag() {
    local dag_id=$1
    local execution_date=$(date -u +"%Y-%m-%dT%H:%M:%S.000Z")
    
    print_status "Triggering DAG: $dag_id"
    
    curl -X POST \
        -H "Content-Type: application/json" \
        -u "$USERNAME:$PASSWORD" \
        -d "{\"execution_date\": \"$execution_date\"}" \
        "$AIRFLOW_URL/api/v1/dags/$dag_id/dagRuns" \
        -s -o /dev/null -w "HTTP Status: %{http_code}\n"
    
    if [ $? -eq 0 ]; then
        print_success "DAG $dag_id triggered successfully"
        return 0
    else
        print_error "Failed to trigger DAG $dag_id"
        return 1
    fi
}

# Function to check DAG status
check_dag_status() {
    local dag_id=$1
    
    print_status "Checking status of DAG: $dag_id"
    
    response=$(curl -s -u "$USERNAME:$PASSWORD" \
        "$AIRFLOW_URL/api/v1/dags/$dag_id/dagRuns?limit=1&order_by=-execution_date")
    
    if [ $? -eq 0 ]; then
        state=$(echo $response | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    if data['dag_runs']:
        print(data['dag_runs'][0]['state'])
    else:
        print('no_runs')
except:
    print('error')
")
        echo "DAG Status: $state"
        return 0
    else
        print_error "Failed to check DAG status"
        return 1
    fi
}

# Function to wait for DAG completion
wait_for_dag() {
    local dag_id=$1
    local max_wait=${2:-1800}  # Default 30 minutes
    local wait_time=0
    local check_interval=30
    
    print_status "Waiting for DAG $dag_id to complete (max wait: ${max_wait}s)"
    
    while [ $wait_time -lt $max_wait ]; do
        response=$(curl -s -u "$USERNAME:$PASSWORD" \
            "$AIRFLOW_URL/api/v1/dags/$dag_id/dagRuns?limit=1&order_by=-execution_date")
        
        if [ $? -eq 0 ]; then
            state=$(echo $response | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    if data['dag_runs']:
        print(data['dag_runs'][0]['state'])
    else:
        print('no_runs')
except:
    print('error')
")
            
            case $state in
                "success")
                    print_success "DAG $dag_id completed successfully"
                    return 0
                    ;;
                "failed")
                    print_error "DAG $dag_id failed"
                    return 1
                    ;;
                "running")
                    print_status "DAG $dag_id still running... (waited ${wait_time}s)"
                    ;;
                *)
                    print_warning "DAG $dag_id status: $state"
                    ;;
            esac
        fi
        
        sleep $check_interval
        wait_time=$((wait_time + check_interval))
    done
    
    print_error "DAG $dag_id did not complete within ${max_wait} seconds"
    return 1
}

# Function to list MLflow experiments
list_experiments() {
    print_status "Listing MLflow experiments"
    
    response=$(curl -s "$MLFLOW_URL/api/2.0/mlflow/experiments/list")
    
    if [ $? -eq 0 ]; then
        echo $response | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    print('Available Experiments:')
    for exp in data.get('experiments', []):
        print(f\"  - {exp['name']} (ID: {exp['experiment_id']})\")
except Exception as e:
    print(f'Error parsing response: {e}')
"
    else
        print_error "Failed to list experiments"
    fi
}

# Function to get latest model versions
get_model_versions() {
    local model_name=$1
    
    print_status "Getting versions for model: $model_name"
    
    response=$(curl -s "$MLFLOW_URL/api/2.0/mlflow/registered-models/get?name=$model_name")
    
    if [ $? -eq 0 ]; then
        echo $response | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    model = data.get('registered_model', {})
    print(f\"Model: {model.get('name', 'Unknown')}\")
    print('Latest Versions:')
    for version in model.get('latest_versions', []):
        print(f\"  - Version {version['version']}: {version['current_stage']} ({version['status']})\")
except Exception as e:
    print(f'Error parsing response: {e}')
"
    else
        print_error "Failed to get model versions"
    fi
}

# Main script logic
case "${1:-help}" in
    "ml-training")
        print_status "Starting ML training pipeline"
        trigger_dag "ml_training_pipeline"
        wait_for_dag "ml_training_pipeline"
        ;;
    
    "recommendation-training")
        print_status "Starting recommendation training pipeline"
        trigger_dag "recommendation_training_pipeline"
        wait_for_dag "recommendation_training_pipeline"
        ;;
    
    "both")
        print_status "Starting both training pipelines"
        trigger_dag "ml_training_pipeline"
        trigger_dag "recommendation_training_pipeline"
        
        print_status "Waiting for ML training pipeline"
        wait_for_dag "ml_training_pipeline" &
        ml_pid=$!
        
        print_status "Waiting for recommendation training pipeline"
        wait_for_dag "recommendation_training_pipeline" &
        rec_pid=$!
        
        wait $ml_pid
        ml_result=$?
        wait $rec_pid
        rec_result=$?
        
        if [ $ml_result -eq 0 ] && [ $rec_result -eq 0 ]; then
            print_success "Both pipelines completed successfully"
        else
            print_error "One or more pipelines failed"
            exit 1
        fi
        ;;
    
    "status")
        print_status "Checking pipeline status"
        check_dag_status "ml_training_pipeline"
        check_dag_status "recommendation_training_pipeline"
        ;;
    
    "experiments")
        list_experiments
        ;;
    
    "models")
        if [ -n "$2" ]; then
            get_model_versions "$2"
        else
            print_status "Getting all registered models"
            response=$(curl -s "$MLFLOW_URL/api/2.0/mlflow/registered-models/list")
            echo $response | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    print('Registered Models:')
    for model in data.get('registered_models', []):
        print(f\"  - {model['name']}\")
except Exception as e:
    print(f'Error parsing response: {e}')
"
        fi
        ;;
    
    "promote")
        if [ -z "$2" ] || [ -z "$3" ] || [ -z "$4" ]; then
            print_error "Usage: $0 promote <model_name> <version> <stage>"
            print_error "Stages: Staging, Production, Archived"
            exit 1
        fi
        
        model_name=$2
        version=$3
        stage=$4
        
        print_status "Promoting model $model_name version $version to $stage"
        
        curl -X POST \
            -H "Content-Type: application/json" \
            -d "{
                \"name\": \"$model_name\",
                \"version\": \"$version\",
                \"stage\": \"$stage\",
                \"archive_existing_versions\": true
            }" \
            "$MLFLOW_URL/api/2.0/mlflow/model-versions/transition-stage"
        
        if [ $? -eq 0 ]; then
            print_success "Model promoted successfully"
        else
            print_error "Failed to promote model"
            exit 1
        fi
        ;;
    
    "cleanup")
        print_status "Cleaning up old runs and artifacts"
        
        # This would typically involve more sophisticated cleanup logic
        print_warning "Cleanup functionality not implemented yet"
        print_status "Manual cleanup steps:"
        echo "  1. Use MLflow UI to delete old experiments"
        echo "  2. Use Airflow UI to clear old DAG runs"
        echo "  3. Clean up MinIO artifacts if needed"
        ;;
    
    "help"|*)
        echo "ML Training Platform - Pipeline Management Script"
        echo ""
        echo "Usage: $0 <command> [arguments]"
        echo ""
        echo "Commands:"
        echo "  ml-training              - Run ML training pipeline"
        echo "  recommendation-training  - Run recommendation training pipeline"
        echo "  both                     - Run both pipelines"
        echo "  status                   - Check pipeline status"
        echo "  experiments              - List MLflow experiments"
        echo "  models [model_name]      - List models or get specific model info"
        echo "  promote <model> <ver> <stage> - Promote model to stage"
        echo "  cleanup                  - Clean up old runs and artifacts"
        echo "  help                     - Show this help message"
        echo ""
        echo "Examples:"
        echo "  $0 ml-training"
        echo "  $0 models recommendation_classifier"
        echo "  $0 promote recommendation_classifier 1 Production"
        ;;
esac
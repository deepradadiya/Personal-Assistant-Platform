#!/bin/bash

# Model Deployment Script
# Automates the deployment of ML models to Kubernetes

set -e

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

# Default values
MODEL_NAME=""
MODEL_VERSION=""
MODEL_STAGE="Production"
NAMESPACE="model-serving"
REPLICAS=2
DEPLOYMENT_TYPE="local"  # local or kubernetes
BUILD_IMAGE=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--model-name)
            MODEL_NAME="$2"
            shift 2
            ;;
        -v|--model-version)
            MODEL_VERSION="$2"
            shift 2
            ;;
        -s|--model-stage)
            MODEL_STAGE="$2"
            shift 2
            ;;
        --namespace)
            NAMESPACE="$2"
            shift 2
            ;;
        -r|--replicas)
            REPLICAS="$2"
            shift 2
            ;;
        -t|--type)
            DEPLOYMENT_TYPE="$2"
            shift 2
            ;;
        -b|--build)
            BUILD_IMAGE=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -n, --model-name     Model name (required)"
            echo "  -v, --model-version  Model version"
            echo "  -s, --model-stage    Model stage (default: Production)"
            echo "  --namespace          Kubernetes namespace (default: model-serving)"
            echo "  -r, --replicas       Number of replicas (default: 2)"
            echo "  -t, --type           Deployment type: local or kubernetes (default: local)"
            echo "  -b, --build          Build Docker image"
            echo "  -h, --help           Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 -n my_model -v 1 -t local"
            echo "  $0 -n my_model -s Production -t kubernetes -r 3"
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Validate required parameters
if [ -z "$MODEL_NAME" ]; then
    print_error "Model name is required. Use -n or --model-name"
    exit 1
fi

print_status "Starting model deployment..."
print_status "Model: $MODEL_NAME"
print_status "Version: ${MODEL_VERSION:-latest}"
print_status "Stage: $MODEL_STAGE"
print_status "Deployment type: $DEPLOYMENT_TYPE"

# Build Docker image if requested
if [ "$BUILD_IMAGE" = true ]; then
    print_status "Building Docker image..."
    
    docker build -t model-inference:latest .
    
    if [ $? -eq 0 ]; then
        print_success "Docker image built successfully"
    else
        print_error "Failed to build Docker image"
        exit 1
    fi
fi

# Deploy based on type
case $DEPLOYMENT_TYPE in
    "local")
        deploy_local
        ;;
    "kubernetes")
        deploy_kubernetes
        ;;
    *)
        print_error "Invalid deployment type: $DEPLOYMENT_TYPE"
        exit 1
        ;;
esac

deploy_local() {
    print_status "Deploying to local Docker environment..."
    
    # Create environment file
    cat > .env << EOF
MODEL_NAME=$MODEL_NAME
MODEL_VERSION=$MODEL_VERSION
MODEL_STAGE=$MODEL_STAGE
MLFLOW_TRACKING_URI=http://mlflow:5000
PORT=8000
LOG_LEVEL=INFO
EOF
    
    # Start services
    docker-compose down
    docker-compose up -d
    
    # Wait for services to be ready
    print_status "Waiting for services to be ready..."
    sleep 30
    
    # Health check
    if curl -f http://localhost:8000/health > /dev/null 2>&1; then
        print_success "Local deployment successful!"
        print_status "Service available at: http://localhost:8000"
        print_status "API docs at: http://localhost:8000/docs"
    else
        print_error "Health check failed"
        exit 1
    fi
}

deploy_kubernetes() {
    print_status "Deploying to Kubernetes..."
    
    # Check if kubectl is available
    if ! command -v kubectl &> /dev/null; then
        print_error "kubectl is not installed or not in PATH"
        exit 1
    fi
    
    # Create namespace if it doesn't exist
    kubectl get namespace $NAMESPACE > /dev/null 2>&1 || {
        print_status "Creating namespace: $NAMESPACE"
        kubectl apply -f kubernetes/namespace.yaml
    }
    
    # Apply ConfigMap and Secrets
    print_status "Applying configuration..."
    kubectl apply -f kubernetes/configmap.yaml
    
    # Generate deployment with environment variables
    generate_k8s_deployment
    
    # Apply deployment
    print_status "Applying deployment..."
    kubectl apply -f /tmp/deployment-generated.yaml
    
    # Apply ingress
    kubectl apply -f kubernetes/ingress.yaml
    
    # Wait for deployment to be ready
    print_status "Waiting for deployment to be ready..."
    kubectl rollout status deployment/model-inference -n $NAMESPACE --timeout=300s
    
    # Get service information
    SERVICE_IP=$(kubectl get service model-inference-service -n $NAMESPACE -o jsonpath='{.spec.clusterIP}')
    
    print_success "Kubernetes deployment successful!"
    print_status "Service IP: $SERVICE_IP"
    print_status "Check status: kubectl get pods -n $NAMESPACE"
}

generate_k8s_deployment() {
    # Generate deployment YAML with environment variables
    cat > /tmp/deployment-generated.yaml << EOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: model-inference
  namespace: $NAMESPACE
  labels:
    app: model-inference
    model: $MODEL_NAME
    version: ${MODEL_VERSION:-latest}
spec:
  replicas: $REPLICAS
  selector:
    matchLabels:
      app: model-inference
  template:
    metadata:
      labels:
        app: model-inference
        model: $MODEL_NAME
        version: ${MODEL_VERSION:-latest}
    spec:
      containers:
      - name: model-server
        image: model-inference:latest
        ports:
        - containerPort: 8000
        env:
        - name: MODEL_NAME
          value: "$MODEL_NAME"
        - name: MODEL_VERSION
          value: "$MODEL_VERSION"
        - name: MODEL_STAGE
          value: "$MODEL_STAGE"
        - name: MLFLOW_TRACKING_URI
          valueFrom:
            configMapKeyRef:
              name: model-inference-config
              key: MLFLOW_TRACKING_URI
        resources:
          requests:
            cpu: 100m
            memory: 256Mi
          limits:
            cpu: 500m
            memory: 512Mi
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: model-inference-service
  namespace: $NAMESPACE
spec:
  selector:
    app: model-inference
  ports:
  - port: 80
    targetPort: 8000
  type: ClusterIP
EOF
}

print_success "Deployment script completed!"
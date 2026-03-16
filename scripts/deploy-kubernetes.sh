#!/bin/bash

# AI Platform - Kubernetes Deployment Script
# Deploys the entire platform to Kubernetes cluster

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}AI Platform - Kubernetes Deployment${NC}"
echo -e "${GREEN}========================================${NC}"

# Check if kubectl is installed
if ! command -v kubectl &> /dev/null; then
    echo -e "${RED}Error: kubectl is not installed${NC}"
    exit 1
fi

# Check if cluster is accessible
if ! kubectl cluster-info &> /dev/null; then
    echo -e "${RED}Error: Cannot connect to Kubernetes cluster${NC}"
    exit 1
fi

# Function to wait for deployment
wait_for_deployment() {
    local deployment=$1
    local namespace=$2
    echo -e "${YELLOW}Waiting for $deployment to be ready...${NC}"
    kubectl wait --for=condition=available --timeout=300s deployment/$deployment -n $namespace
    echo -e "${GREEN}✓ $deployment is ready${NC}"
}

# Create namespace
echo -e "${BLUE}Creating namespace...${NC}"
kubectl apply -f infrastructure/kubernetes/00-namespace.yaml

# Apply ConfigMaps and Secrets
echo -e "${BLUE}Applying ConfigMaps and Secrets...${NC}"
kubectl apply -f infrastructure/kubernetes/01-configmap.yaml
kubectl apply -f infrastructure/kubernetes/02-secrets.yaml

# Create Persistent Volumes
echo -e "${BLUE}Creating Persistent Volumes...${NC}"
kubectl apply -f infrastructure/kubernetes/03-persistent-volumes.yaml

# Deploy PostgreSQL
echo -e "${BLUE}Deploying PostgreSQL...${NC}"
kubectl apply -f infrastructure/kubernetes/04-postgres-deployment.yaml
wait_for_deployment "postgres" "ai-platform"

# Deploy Redis
echo -e "${BLUE}Deploying Redis...${NC}"
kubectl apply -f infrastructure/kubernetes/postgres.yaml
wait_for_deployment "redis" "ai-platform"

# Deploy Elasticsearch
echo -e "${BLUE}Deploying Elasticsearch...${NC}"
kubectl apply -f infrastructure/kubernetes/postgres.yaml
wait_for_deployment "elasticsearch" "ai-platform"

# Deploy Core Services
echo -e "${BLUE}Deploying Core Services...${NC}"
kubectl apply -f infrastructure/kubernetes/05-core-services.yaml

# Wait for all core services
services=("api-gateway" "multimodal-service" "recommendation-service" "search-service" "llm-service")
for service in "${services[@]}"; do
    wait_for_deployment "$service" "ai-platform"
done

# Deploy Frontend
echo -e "${BLUE}Deploying Frontend...${NC}"
kubectl apply -f infrastructure/kubernetes/services.yaml

# Get service URLs
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Deployment Complete!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Getting service information..."
kubectl get services -n ai-platform

echo ""
echo "To access the API Gateway:"
echo "  kubectl port-forward -n ai-platform svc/api-gateway 8000:80"
echo ""
echo "To access the Frontend:"
echo "  kubectl port-forward -n ai-platform svc/frontend 3000:3000"
echo ""
echo "To view logs:"
echo "  kubectl logs -n ai-platform -l app=[service-name] -f"
echo ""
echo "To check pod status:"
echo "  kubectl get pods -n ai-platform"
echo ""
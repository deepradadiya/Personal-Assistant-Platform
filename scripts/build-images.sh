#!/bin/bash

# AI Platform - Docker Image Build Script
# Builds all Docker images for the platform

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
REGISTRY=${DOCKER_REGISTRY:-"ai-platform"}
VERSION=${VERSION:-"latest"}
BUILD_ARGS=${BUILD_ARGS:-""}

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}AI Platform - Building Docker Images${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Registry: $REGISTRY"
echo "Version: $VERSION"
echo ""

# Function to build image
build_image() {
    local service=$1
    local context=$2
    local dockerfile=${3:-"Dockerfile"}
    
    echo -e "${BLUE}Building $service...${NC}"
    docker build \
        -t $REGISTRY/$service:$VERSION \
        -t $REGISTRY/$service:latest \
        -f $context/$dockerfile \
        $BUILD_ARGS \
        $context
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ $service built successfully${NC}"
    else
        echo -e "${RED}✗ Failed to build $service${NC}"
        exit 1
    fi
    echo ""
}

# Build all service images
echo -e "${YELLOW}Building service images...${NC}"
echo ""

build_image "api-gateway" "./services/api-gateway"
build_image "multimodal-service" "./services/multimodal-service"
build_image "recommendation-service" "./services/recommendation-service"
build_image "search-service" "./services/search-service"
build_image "llm-service" "./services/llm-service"
build_image "model-deployment" "./services/model-deployment"
build_image "event-processor" "./services/streaming"
build_image "frontend" "./frontend"
build_image "metrics-exporter" "./monitoring" "Dockerfile.metrics"

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}All images built successfully!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "Built images:"
docker images | grep $REGISTRY
echo ""
echo "To push images to registry:"
echo "  docker push $REGISTRY/[service-name]:$VERSION"
echo ""
echo "To tag for different registry:"
echo "  docker tag $REGISTRY/[service-name]:$VERSION [new-registry]/[service-name]:$VERSION"
echo ""
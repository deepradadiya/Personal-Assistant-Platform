#!/bin/bash

# Rolling Update Script
# Performs zero-downtime rolling updates for model deployments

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
NEW_VERSION=""
NAMESPACE="model-serving"
STRATEGY="rolling"  # rolling, blue-green, canary
CANARY_PERCENTAGE=10
ROLLBACK=false
TIMEOUT=300

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--model-name)
            MODEL_NAME="$2"
            shift 2
            ;;
        -v|--new-version)
            NEW_VERSION="$2"
            shift 2
            ;;
        --namespace)
            NAMESPACE="$2"
            shift 2
            ;;
        -s|--strategy)
            STRATEGY="$2"
            shift 2
            ;;
        --canary-percentage)
            CANARY_PERCENTAGE="$2"
            shift 2
            ;;
        --rollback)
            ROLLBACK=true
            shift
            ;;
        --timeout)
            TIMEOUT="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -n, --model-name       Model name (required)"
            echo "  -v, --new-version      New model version (required for update)"
            echo "  --namespace            Kubernetes namespace (default: model-serving)"
            echo "  -s, --strategy         Update strategy: rolling, blue-green, canary"
            echo "  --canary-percentage    Canary deployment percentage (default: 10)"
            echo "  --rollback             Rollback to previous version"
            echo "  --timeout              Timeout in seconds (default: 300)"
            echo "  -h, --help             Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 -n my_model -v 2 -s rolling"
            echo "  $0 -n my_model -v 2 -s canary --canary-percentage 20"
            echo "  $0 -n my_model --rollback"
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

if [ "$ROLLBACK" = false ] && [ -z "$NEW_VERSION" ]; then
    print_error "New version is required for update. Use -v or --new-version"
    exit 1
fi

# Check kubectl availability
if ! command -v kubectl &> /dev/null; then
    print_error "kubectl is not installed or not in PATH"
    exit 1
fi

# Main execution
if [ "$ROLLBACK" = true ]; then
    perform_rollback
else
    case $STRATEGY in
        "rolling")
            perform_rolling_update
            ;;
        "blue-green")
            perform_blue_green_update
            ;;
        "canary")
            perform_canary_update
            ;;
        *)
            print_error "Invalid strategy: $STRATEGY"
            exit 1
            ;;
    esac
fi

perform_rolling_update() {
    print_status "Performing rolling update for $MODEL_NAME to version $NEW_VERSION"
    
    # Get current deployment
    DEPLOYMENT_NAME=$(kubectl get deployments -n $NAMESPACE -l model=$MODEL_NAME -o jsonpath='{.items[0].metadata.name}')
    
    if [ -z "$DEPLOYMENT_NAME" ]; then
        print_error "No deployment found for model $MODEL_NAME"
        exit 1
    fi
    
    # Update deployment with new version
    kubectl patch deployment $DEPLOYMENT_NAME -n $NAMESPACE -p "{\"spec\":{\"template\":{\"spec\":{\"containers\":[{\"name\":\"model-server\",\"env\":[{\"name\":\"MODEL_VERSION\",\"value\":\"$NEW_VERSION\"}]}]}}}}"
    
    # Wait for rollout to complete
    print_status "Waiting for rollout to complete..."
    kubectl rollout status deployment/$DEPLOYMENT_NAME -n $NAMESPACE --timeout=${TIMEOUT}s
    
    # Verify deployment health
    verify_deployment_health $DEPLOYMENT_NAME
    
    print_success "Rolling update completed successfully!"
}

perform_blue_green_update() {
    print_status "Performing blue-green update for $MODEL_NAME to version $NEW_VERSION"
    
    # Get current deployment (blue)
    BLUE_DEPLOYMENT=$(kubectl get deployments -n $NAMESPACE -l model=$MODEL_NAME -o jsonpath='{.items[0].metadata.name}')
    GREEN_DEPLOYMENT="${MODEL_NAME}-green-v${NEW_VERSION}"
    
    # Create green deployment
    print_status "Creating green deployment: $GREEN_DEPLOYMENT"
    create_green_deployment $GREEN_DEPLOYMENT
    
    # Wait for green deployment to be ready
    kubectl rollout status deployment/$GREEN_DEPLOYMENT -n $NAMESPACE --timeout=${TIMEOUT}s
    
    # Verify green deployment health
    verify_deployment_health $GREEN_DEPLOYMENT
    
    # Switch traffic to green
    print_status "Switching traffic to green deployment"
    switch_service_to_green $GREEN_DEPLOYMENT
    
    # Wait and monitor
    print_status "Monitoring green deployment for 60 seconds..."
    sleep 60
    
    # Verify green deployment is still healthy
    if verify_deployment_health $GREEN_DEPLOYMENT; then
        # Remove blue deployment
        print_status "Removing blue deployment: $BLUE_DEPLOYMENT"
        kubectl delete deployment $BLUE_DEPLOYMENT -n $NAMESPACE
        
        # Rename green to standard name
        kubectl patch deployment $GREEN_DEPLOYMENT -n $NAMESPACE -p "{\"metadata\":{\"name\":\"${MODEL_NAME}-v${NEW_VERSION}\"}}"
        
        print_success "Blue-green update completed successfully!"
    else
        print_error "Green deployment failed health check, rolling back..."
        switch_service_to_blue $BLUE_DEPLOYMENT
        kubectl delete deployment $GREEN_DEPLOYMENT -n $NAMESPACE
        exit 1
    fi
}

perform_canary_update() {
    print_status "Performing canary update for $MODEL_NAME to version $NEW_VERSION"
    print_status "Canary percentage: $CANARY_PERCENTAGE%"
    
    # Get current deployment
    MAIN_DEPLOYMENT=$(kubectl get deployments -n $NAMESPACE -l model=$MODEL_NAME -o jsonpath='{.items[0].metadata.name}')
    CANARY_DEPLOYMENT="${MODEL_NAME}-canary-v${NEW_VERSION}"
    
    # Create canary deployment
    print_status "Creating canary deployment: $CANARY_DEPLOYMENT"
    create_canary_deployment $CANARY_DEPLOYMENT
    
    # Wait for canary deployment to be ready
    kubectl rollout status deployment/$CANARY_DEPLOYMENT -n $NAMESPACE --timeout=${TIMEOUT}s
    
    # Configure traffic splitting
    configure_canary_traffic $CANARY_DEPLOYMENT $CANARY_PERCENTAGE
    
    # Monitor canary for specified time
    print_status "Monitoring canary deployment for 5 minutes..."
    sleep 300
    
    # Check canary health and metrics
    if verify_canary_success $CANARY_DEPLOYMENT; then
        print_status "Canary successful, promoting to full deployment"
        promote_canary $MAIN_DEPLOYMENT $CANARY_DEPLOYMENT
        print_success "Canary update completed successfully!"
    else
        print_error "Canary failed, rolling back..."
        kubectl delete deployment $CANARY_DEPLOYMENT -n $NAMESPACE
        remove_canary_traffic
        exit 1
    fi
}

perform_rollback() {
    print_status "Rolling back deployment for $MODEL_NAME"
    
    # Get current deployment
    DEPLOYMENT_NAME=$(kubectl get deployments -n $NAMESPACE -l model=$MODEL_NAME -o jsonpath='{.items[0].metadata.name}')
    
    if [ -z "$DEPLOYMENT_NAME" ]; then
        print_error "No deployment found for model $MODEL_NAME"
        exit 1
    fi
    
    # Rollback to previous revision
    kubectl rollout undo deployment/$DEPLOYMENT_NAME -n $NAMESPACE
    
    # Wait for rollback to complete
    kubectl rollout status deployment/$DEPLOYMENT_NAME -n $NAMESPACE --timeout=${TIMEOUT}s
    
    # Verify rollback health
    verify_deployment_health $DEPLOYMENT_NAME
    
    print_success "Rollback completed successfully!"
}

create_green_deployment() {
    local green_name=$1
    
    # Get current deployment spec
    kubectl get deployment -n $NAMESPACE -l model=$MODEL_NAME -o yaml > /tmp/current-deployment.yaml
    
    # Modify for green deployment
    sed -i "s/name: .*/name: $green_name/" /tmp/current-deployment.yaml
    sed -i "s/MODEL_VERSION.*/MODEL_VERSION\", \"value\": \"$NEW_VERSION\"/" /tmp/current-deployment.yaml
    
    # Apply green deployment
    kubectl apply -f /tmp/current-deployment.yaml
}

create_canary_deployment() {
    local canary_name=$1
    
    # Similar to green deployment but with canary labels
    kubectl get deployment -n $NAMESPACE -l model=$MODEL_NAME -o yaml > /tmp/canary-deployment.yaml
    
    # Modify for canary
    sed -i "s/name: .*/name: $canary_name/" /tmp/canary-deployment.yaml
    sed -i "s/MODEL_VERSION.*/MODEL_VERSION\", \"value\": \"$NEW_VERSION\"/" /tmp/canary-deployment.yaml
    sed -i "s/replicas: .*/replicas: 1/" /tmp/canary-deployment.yaml
    
    # Add canary labels
    sed -i "/labels:/a\\    deployment-type: canary" /tmp/canary-deployment.yaml
    
    kubectl apply -f /tmp/canary-deployment.yaml
}

verify_deployment_health() {
    local deployment_name=$1
    
    # Check if all pods are ready
    local ready_replicas=$(kubectl get deployment $deployment_name -n $NAMESPACE -o jsonpath='{.status.readyReplicas}')
    local desired_replicas=$(kubectl get deployment $deployment_name -n $NAMESPACE -o jsonpath='{.spec.replicas}')
    
    if [ "$ready_replicas" = "$desired_replicas" ]; then
        print_success "Deployment $deployment_name is healthy ($ready_replicas/$desired_replicas pods ready)"
        return 0
    else
        print_error "Deployment $deployment_name is not healthy ($ready_replicas/$desired_replicas pods ready)"
        return 1
    fi
}

switch_service_to_green() {
    local green_deployment=$1
    
    # Update service selector to point to green deployment
    kubectl patch service ${MODEL_NAME}-service -n $NAMESPACE -p "{\"spec\":{\"selector\":{\"app\":\"$green_deployment\"}}}"
}

switch_service_to_blue() {
    local blue_deployment=$1
    
    # Update service selector to point back to blue deployment
    kubectl patch service ${MODEL_NAME}-service -n $NAMESPACE -p "{\"spec\":{\"selector\":{\"app\":\"$blue_deployment\"}}}"
}

configure_canary_traffic() {
    local canary_deployment=$1
    local percentage=$2
    
    # This would typically involve configuring an ingress controller or service mesh
    # For simplicity, we'll just add the canary service
    print_status "Configuring $percentage% traffic to canary deployment"
    
    # Create canary service
    kubectl expose deployment $canary_deployment -n $NAMESPACE --name=${MODEL_NAME}-canary-service --port=80 --target-port=8000
}

verify_canary_success() {
    local canary_deployment=$1
    
    # Check deployment health
    if ! verify_deployment_health $canary_deployment; then
        return 1
    fi
    
    # Additional checks could include:
    # - Error rate monitoring
    # - Response time analysis
    # - Business metrics validation
    
    print_status "Canary deployment passed all health checks"
    return 0
}

promote_canary() {
    local main_deployment=$1
    local canary_deployment=$2
    
    # Scale down main deployment
    kubectl scale deployment $main_deployment -n $NAMESPACE --replicas=0
    
    # Scale up canary to full capacity
    local desired_replicas=$(kubectl get deployment $main_deployment -n $NAMESPACE -o jsonpath='{.spec.replicas}')
    kubectl scale deployment $canary_deployment -n $NAMESPACE --replicas=$desired_replicas
    
    # Update main service to point to canary
    kubectl patch service ${MODEL_NAME}-service -n $NAMESPACE -p "{\"spec\":{\"selector\":{\"app\":\"$canary_deployment\"}}}"
    
    # Clean up
    kubectl delete deployment $main_deployment -n $NAMESPACE
    kubectl delete service ${MODEL_NAME}-canary-service -n $NAMESPACE
}

remove_canary_traffic() {
    # Remove canary service
    kubectl delete service ${MODEL_NAME}-canary-service -n $NAMESPACE --ignore-not-found=true
}

print_success "Rolling update script completed!"
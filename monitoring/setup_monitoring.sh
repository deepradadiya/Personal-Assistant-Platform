#!/bin/bash

# AI Platform Monitoring Setup Script
# Sets up Prometheus, Grafana, and related monitoring infrastructure

set -e

echo "🚀 Setting up AI Platform Monitoring Stack..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker and Docker Compose are installed
check_dependencies() {
    print_status "Checking dependencies..."
    
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_status "Dependencies check passed ✅"
}

# Create necessary directories
create_directories() {
    print_status "Creating monitoring directories..."
    
    mkdir -p monitoring/grafana/dashboards
    mkdir -p monitoring/grafana/datasources
    mkdir -p monitoring/grafana/dashboard-configs
    mkdir -p monitoring/data/prometheus
    mkdir -p monitoring/data/grafana
    mkdir -p monitoring/data/alertmanager
    
    print_status "Directories created ✅"
}

# Set proper permissions
set_permissions() {
    print_status "Setting permissions..."
    
    # Grafana needs specific user permissions
    sudo chown -R 472:472 monitoring/data/grafana 2>/dev/null || true
    
    # Prometheus data directory
    sudo chown -R 65534:65534 monitoring/data/prometheus 2>/dev/null || true
    
    # AlertManager data directory
    sudo chown -R 65534:65534 monitoring/data/alertmanager 2>/dev/null || true
    
    print_status "Permissions set ✅"
}

# Copy dashboard files to the correct location
setup_dashboards() {
    print_status "Setting up Grafana dashboards..."
    
    # Copy dashboard JSON files to the provisioning directory
    cp monitoring/grafana/dashboards/*.json monitoring/data/grafana/dashboards/ 2>/dev/null || true
    
    print_status "Dashboards configured ✅"
}

# Build custom metrics exporter image
build_metrics_exporter() {
    print_status "Building metrics exporter Docker image..."
    
    cd monitoring
    docker build -f Dockerfile.metrics -t ai-platform/metrics-exporter:latest .
    cd ..
    
    print_status "Metrics exporter image built ✅"
}

# Create Docker networks if they don't exist
create_networks() {
    print_status "Creating Docker networks..."
    
    docker network create monitoring 2>/dev/null || print_warning "Network 'monitoring' already exists"
    docker network create kafka_network 2>/dev/null || print_warning "Network 'kafka_network' already exists"
    docker network create postgres_network 2>/dev/null || print_warning "Network 'postgres_network' already exists"
    
    print_status "Networks created ✅"
}

# Start monitoring services
start_services() {
    print_status "Starting monitoring services..."
    
    cd monitoring
    docker-compose -f docker-compose.monitoring.yml up -d
    cd ..
    
    print_status "Monitoring services started ✅"
}

# Wait for services to be ready
wait_for_services() {
    print_status "Waiting for services to be ready..."
    
    # Wait for Prometheus
    print_status "Waiting for Prometheus..."
    timeout=60
    while ! curl -s http://localhost:9090/-/ready > /dev/null 2>&1; do
        sleep 2
        timeout=$((timeout - 2))
        if [ $timeout -le 0 ]; then
            print_error "Prometheus failed to start within 60 seconds"
            exit 1
        fi
    done
    print_status "Prometheus is ready ✅"
    
    # Wait for Grafana
    print_status "Waiting for Grafana..."
    timeout=60
    while ! curl -s http://localhost:3000/api/health > /dev/null 2>&1; do
        sleep 2
        timeout=$((timeout - 2))
        if [ $timeout -le 0 ]; then
            print_error "Grafana failed to start within 60 seconds"
            exit 1
        fi
    done
    print_status "Grafana is ready ✅"
}

# Display access information
show_access_info() {
    print_status "🎉 Monitoring stack is ready!"
    echo ""
    echo "Access URLs:"
    echo "  📊 Grafana:      http://localhost:3000 (admin/admin123)"
    echo "  📈 Prometheus:   http://localhost:9090"
    echo "  🚨 AlertManager: http://localhost:9093"
    echo "  📊 Metrics:      http://localhost:9091/metrics"
    echo ""
    echo "Default Grafana Dashboards:"
    echo "  • AI Platform Overview"
    echo "  • Model Performance"
    echo "  • Business Metrics"
    echo ""
    echo "To stop the monitoring stack:"
    echo "  cd monitoring && docker-compose -f docker-compose.monitoring.yml down"
    echo ""
}

# Main execution
main() {
    echo "🔧 AI Platform Monitoring Setup"
    echo "================================"
    
    check_dependencies
    create_directories
    set_permissions
    setup_dashboards
    build_metrics_exporter
    create_networks
    start_services
    wait_for_services
    show_access_info
    
    print_status "Setup completed successfully! 🎉"
}

# Handle script interruption
trap 'print_error "Setup interrupted"; exit 1' INT TERM

# Run main function
main "$@"
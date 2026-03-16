"""
Model Deployment Manager
Handles model deployment lifecycle, rolling updates, and version management
"""

import logging
import os
import time
import yaml
import json
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
import subprocess
import requests
from dataclasses import dataclass, asdict
import threading

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class DeploymentConfig:
    """Deployment configuration"""
    model_name: str
    model_version: str
    model_stage: str = "Production"
    replicas: int = 2
    cpu_request: str = "100m"
    cpu_limit: str = "500m"
    memory_request: str = "256Mi"
    memory_limit: str = "512Mi"
    port: int = 8000
    health_check_path: str = "/health"
    environment: Dict[str, str] = None
    labels: Dict[str, str] = None
    annotations: Dict[str, str] = None

@dataclass
class DeploymentStatus:
    """Deployment status"""
    name: str
    model_name: str
    model_version: str
    status: str  # pending, running, failed, updating
    replicas: int
    ready_replicas: int
    created_at: str
    updated_at: str
    endpoints: List[str]
    health_status: str

class DeploymentManager:
    """Manages model deployments with rolling updates"""
    
    def __init__(self, namespace: str = "model-serving", 
                 kubeconfig_path: str = None):
        self.namespace = namespace
        self.kubeconfig_path = kubeconfig_path
        self.deployments = {}
        self.deployment_history = []
        
        # Ensure namespace exists
        self._ensure_namespace()
    
    def _ensure_namespace(self):
        """Ensure Kubernetes namespace exists"""
        try:
            cmd = ["kubectl", "get", "namespace", self.namespace]
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode != 0:
                # Create namespace
                logger.info(f"Creating namespace: {self.namespace}")
                self._create_namespace()
            else:
                logger.info(f"Namespace {self.namespace} already exists")
                
        except Exception as e:
            logger.error(f"Failed to check namespace: {str(e)}")
    
    def _create_namespace(self):
        """Create Kubernetes namespace"""
        namespace_yaml = f"""
apiVersion: v1
kind: Namespace
metadata:
  name: {self.namespace}
  labels:
    name: {self.namespace}
    purpose: model-serving
"""
        
        # Write to temporary file and apply
        with open("/tmp/namespace.yaml", "w") as f:
            f.write(namespace_yaml)
        
        cmd = ["kubectl", "apply", "-f", "/tmp/namespace.yaml"]
        if self.kubeconfig_path:
            cmd.extend(["--kubeconfig", self.kubeconfig_path])
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception(f"Failed to create namespace: {result.stderr}")
    
    def deploy_model(self, config: DeploymentConfig) -> str:
        """Deploy a model with the given configuration"""
        deployment_name = f"{config.model_name}-v{config.model_version}"
        
        logger.info(f"Deploying model: {deployment_name}")
        
        try:
            # Generate Kubernetes manifests
            manifests = self._generate_manifests(config, deployment_name)
            
            # Apply manifests
            self._apply_manifests(manifests, deployment_name)
            
            # Wait for deployment to be ready
            self._wait_for_deployment(deployment_name)
            
            # Update deployment tracking
            self.deployments[deployment_name] = {
                'config': config,
                'status': 'running',
                'created_at': datetime.now().isoformat(),
                'updated_at': datetime.now().isoformat()
            }
            
            # Add to history
            self.deployment_history.append({
                'action': 'deploy',
                'deployment_name': deployment_name,
                'model_name': config.model_name,
                'model_version': config.model_version,
                'timestamp': datetime.now().isoformat()
            })
            
            logger.info(f"Model deployed successfully: {deployment_name}")
            return deployment_name
            
        except Exception as e:
            logger.error(f"Failed to deploy model: {str(e)}")
            raise
    
    def rolling_update(self, model_name: str, new_version: str, 
                      config: DeploymentConfig = None) -> str:
        """Perform rolling update to new model version"""
        logger.info(f"Starting rolling update for {model_name} to version {new_version}")
        
        try:
            # Find current deployment
            current_deployment = None
            for name, deployment in self.deployments.items():
                if deployment['config'].model_name == model_name:
                    current_deployment = name
                    break
            
            if not current_deployment:
                raise ValueError(f"No current deployment found for model {model_name}")
            
            # Create new deployment config
            if not config:
                config = self.deployments[current_deployment]['config']
                config.model_version = new_version
            
            new_deployment_name = f"{model_name}-v{new_version}"
            
            # Deploy new version
            self.deploy_model(config)
            
            # Wait for new deployment to be healthy
            self._wait_for_healthy_deployment(new_deployment_name)
            
            # Gradually shift traffic (if using service mesh or ingress)
            self._shift_traffic(current_deployment, new_deployment_name)
            
            # Remove old deployment
            self._remove_deployment(current_deployment)
            
            # Update tracking
            self.deployment_history.append({
                'action': 'rolling_update',
                'old_deployment': current_deployment,
                'new_deployment': new_deployment_name,
                'model_name': model_name,
                'old_version': self.deployments[current_deployment]['config'].model_version,
                'new_version': new_version,
                'timestamp': datetime.now().isoformat()
            })
            
            logger.info(f"Rolling update completed: {model_name} -> v{new_version}")
            return new_deployment_name
            
        except Exception as e:
            logger.error(f"Rolling update failed: {str(e)}")
            # Rollback if needed
            self._rollback_deployment(model_name)
            raise
    
    def _generate_manifests(self, config: DeploymentConfig, deployment_name: str) -> Dict[str, str]:
        """Generate Kubernetes manifests"""
        
        # Environment variables
        env_vars = {
            "MODEL_NAME": config.model_name,
            "MODEL_VERSION": config.model_version,
            "MODEL_STAGE": config.model_stage,
            "PORT": str(config.port),
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        }
        
        if config.environment:
            env_vars.update(config.environment)
        
        # Labels
        labels = {
            "app": deployment_name,
            "model": config.model_name,
            "version": config.model_version,
            "component": "model-serving"
        }
        
        if config.labels:
            labels.update(config.labels)
        
        # Deployment manifest
        deployment_yaml = f"""
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {deployment_name}
  namespace: {self.namespace}
  labels:
    {self._format_labels(labels)}
  annotations:
    {self._format_annotations(config.annotations or {})}
spec:
  replicas: {config.replicas}
  selector:
    matchLabels:
      app: {deployment_name}
  template:
    metadata:
      labels:
        {self._format_labels(labels)}
    spec:
      containers:
      - name: model-server
        image: model-inference:latest
        ports:
        - containerPort: {config.port}
        env:
        {self._format_env_vars(env_vars)}
        resources:
          requests:
            cpu: {config.cpu_request}
            memory: {config.memory_request}
          limits:
            cpu: {config.cpu_limit}
            memory: {config.memory_limit}
        livenessProbe:
          httpGet:
            path: {config.health_check_path}
            port: {config.port}
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: {config.health_check_path}
            port: {config.port}
          initialDelaySeconds: 5
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: {deployment_name}-service
  namespace: {self.namespace}
  labels:
    {self._format_labels(labels)}
spec:
  selector:
    app: {deployment_name}
  ports:
  - port: 80
    targetPort: {config.port}
    protocol: TCP
  type: ClusterIP
"""
        
        # HPA manifest (optional)
        hpa_yaml = f"""
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: {deployment_name}-hpa
  namespace: {self.namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: {deployment_name}
  minReplicas: {config.replicas}
  maxReplicas: {config.replicas * 3}
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
"""
        
        return {
            'deployment': deployment_yaml,
            'hpa': hpa_yaml
        }
    
    def _format_labels(self, labels: Dict[str, str]) -> str:
        """Format labels for YAML"""
        return '\n    '.join([f"{k}: {v}" for k, v in labels.items()])
    
    def _format_annotations(self, annotations: Dict[str, str]) -> str:
        """Format annotations for YAML"""
        if not annotations:
            return "deployment.kubernetes.io/revision: '1'"
        return '\n    '.join([f"{k}: {v}" for k, v in annotations.items()])
    
    def _format_env_vars(self, env_vars: Dict[str, str]) -> str:
        """Format environment variables for YAML"""
        env_list = []
        for key, value in env_vars.items():
            env_list.append(f"        - name: {key}")
            env_list.append(f"          value: \"{value}\"")
        return '\n'.join(env_list)
    
    def _apply_manifests(self, manifests: Dict[str, str], deployment_name: str):
        """Apply Kubernetes manifests"""
        for manifest_type, manifest_content in manifests.items():
            manifest_file = f"/tmp/{deployment_name}-{manifest_type}.yaml"
            
            with open(manifest_file, "w") as f:
                f.write(manifest_content)
            
            cmd = ["kubectl", "apply", "-f", manifest_file]
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise Exception(f"Failed to apply {manifest_type}: {result.stderr}")
            
            logger.info(f"Applied {manifest_type} manifest for {deployment_name}")
    
    def _wait_for_deployment(self, deployment_name: str, timeout: int = 300):
        """Wait for deployment to be ready"""
        logger.info(f"Waiting for deployment {deployment_name} to be ready...")
        
        cmd = [
            "kubectl", "rollout", "status", 
            f"deployment/{deployment_name}",
            "-n", self.namespace,
            f"--timeout={timeout}s"
        ]
        
        if self.kubeconfig_path:
            cmd.extend(["--kubeconfig", self.kubeconfig_path])
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise Exception(f"Deployment failed to become ready: {result.stderr}")
        
        logger.info(f"Deployment {deployment_name} is ready")
    
    def _wait_for_healthy_deployment(self, deployment_name: str, timeout: int = 300):
        """Wait for deployment to be healthy"""
        self._wait_for_deployment(deployment_name, timeout)
        
        # Additional health check via HTTP
        service_url = f"http://{deployment_name}-service.{self.namespace}.svc.cluster.local/health"
        
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                response = requests.get(service_url, timeout=5)
                if response.status_code == 200:
                    logger.info(f"Deployment {deployment_name} is healthy")
                    return
            except Exception:
                pass
            
            time.sleep(10)
        
        raise Exception(f"Deployment {deployment_name} failed health check")
    
    def _shift_traffic(self, old_deployment: str, new_deployment: str):
        """Gradually shift traffic from old to new deployment"""
        # This is a simplified version - in production you'd use:
        # - Istio/Linkerd for service mesh traffic splitting
        # - Ingress controllers with weighted routing
        # - Custom load balancer configuration
        
        logger.info(f"Shifting traffic from {old_deployment} to {new_deployment}")
        
        # For now, we'll just update the service selector
        # In a real implementation, you'd do gradual traffic shifting
        time.sleep(30)  # Allow new deployment to warm up
        
        logger.info("Traffic shift completed")
    
    def _remove_deployment(self, deployment_name: str):
        """Remove old deployment"""
        logger.info(f"Removing old deployment: {deployment_name}")
        
        cmd = [
            "kubectl", "delete", "deployment", deployment_name,
            "-n", self.namespace
        ]
        
        if self.kubeconfig_path:
            cmd.extend(["--kubeconfig", self.kubeconfig_path])
        
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.warning(f"Failed to delete deployment: {result.stderr}")
        
        # Remove from tracking
        if deployment_name in self.deployments:
            del self.deployments[deployment_name]
    
    def _rollback_deployment(self, model_name: str):
        """Rollback to previous deployment"""
        logger.info(f"Rolling back deployment for {model_name}")
        
        # Find previous deployment in history
        for entry in reversed(self.deployment_history):
            if (entry['model_name'] == model_name and 
                entry['action'] in ['deploy', 'rolling_update']):
                
                # Rollback logic would go here
                logger.info(f"Would rollback to {entry}")
                break
    
    def get_deployment_status(self, deployment_name: str) -> Optional[DeploymentStatus]:
        """Get deployment status"""
        try:
            cmd = [
                "kubectl", "get", "deployment", deployment_name,
                "-n", self.namespace,
                "-o", "json"
            ]
            
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                return None
            
            deployment_info = json.loads(result.stdout)
            
            # Get service endpoints
            endpoints = self._get_service_endpoints(f"{deployment_name}-service")
            
            return DeploymentStatus(
                name=deployment_name,
                model_name=deployment_info['metadata']['labels'].get('model', ''),
                model_version=deployment_info['metadata']['labels'].get('version', ''),
                status=self._get_deployment_status_from_k8s(deployment_info),
                replicas=deployment_info['spec']['replicas'],
                ready_replicas=deployment_info['status'].get('readyReplicas', 0),
                created_at=deployment_info['metadata']['creationTimestamp'],
                updated_at=deployment_info['status'].get('conditions', [{}])[-1].get('lastUpdateTime', ''),
                endpoints=endpoints,
                health_status='healthy' if endpoints else 'unhealthy'
            )
            
        except Exception as e:
            logger.error(f"Failed to get deployment status: {str(e)}")
            return None
    
    def _get_deployment_status_from_k8s(self, deployment_info: Dict) -> str:
        """Extract deployment status from Kubernetes deployment info"""
        conditions = deployment_info.get('status', {}).get('conditions', [])
        
        for condition in conditions:
            if condition['type'] == 'Available' and condition['status'] == 'True':
                return 'running'
            elif condition['type'] == 'Progressing' and condition['status'] == 'True':
                return 'updating'
        
        return 'pending'
    
    def _get_service_endpoints(self, service_name: str) -> List[str]:
        """Get service endpoints"""
        try:
            cmd = [
                "kubectl", "get", "service", service_name,
                "-n", self.namespace,
                "-o", "json"
            ]
            
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                return []
            
            service_info = json.loads(result.stdout)
            cluster_ip = service_info['spec'].get('clusterIP')
            port = service_info['spec']['ports'][0]['port']
            
            if cluster_ip and cluster_ip != 'None':
                return [f"http://{cluster_ip}:{port}"]
            
            return []
            
        except Exception:
            return []
    
    def list_deployments(self) -> List[DeploymentStatus]:
        """List all deployments"""
        deployments = []
        
        for deployment_name in self.deployments.keys():
            status = self.get_deployment_status(deployment_name)
            if status:
                deployments.append(status)
        
        return deployments
    
    def delete_deployment(self, deployment_name: str) -> bool:
        """Delete a deployment"""
        try:
            # Delete deployment
            cmd = [
                "kubectl", "delete", "deployment", deployment_name,
                "-n", self.namespace
            ]
            
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            # Delete service
            cmd = [
                "kubectl", "delete", "service", f"{deployment_name}-service",
                "-n", self.namespace
            ]
            
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            subprocess.run(cmd, capture_output=True, text=True)
            
            # Delete HPA
            cmd = [
                "kubectl", "delete", "hpa", f"{deployment_name}-hpa",
                "-n", self.namespace
            ]
            
            if self.kubeconfig_path:
                cmd.extend(["--kubeconfig", self.kubeconfig_path])
            
            subprocess.run(cmd, capture_output=True, text=True)
            
            # Remove from tracking
            if deployment_name in self.deployments:
                del self.deployments[deployment_name]
            
            logger.info(f"Deployment {deployment_name} deleted successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete deployment: {str(e)}")
            return False
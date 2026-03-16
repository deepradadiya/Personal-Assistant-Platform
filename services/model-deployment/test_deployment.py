"""
Test Suite for Model Deployment System
Tests model loading, inference, and deployment functionality
"""

import pytest
import requests
import time
import json
from typing import Dict, Any
import asyncio
import httpx

class TestModelDeployment:
    """Test suite for model deployment system"""
    
    BASE_URL = "http://localhost:8000"
    DEPLOYMENT_API_URL = "http://localhost:8001"
    
    def test_health_check(self):
        """Test health check endpoint"""
        response = requests.get(f"{self.BASE_URL}/health")
        assert response.status_code == 200
        
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_name" in data
        assert "uptime_seconds" in data
    
    def test_model_info(self):
        """Test model info endpoint"""
        response = requests.get(f"{self.BASE_URL}/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "stage" in data
    
    def test_prediction_single(self):
        """Test single prediction"""
        payload = {
            "data": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "features": ["f1", "f2", "f3", "f4", "f5"]
        }
        
        response = requests.post(f"{self.BASE_URL}/predict", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert "predictions" in data
        assert "model_info" in data
        assert "prediction_id" in data
        assert len(data["predictions"]) == 1
    
    def test_prediction_batch(self):
        """Test batch prediction"""
        payload = {
            "requests": [
                {
                    "data": [[1.0, 2.0, 3.0, 4.0, 5.0]],
                    "features": ["f1", "f2", "f3", "f4", "f5"]
                },
                {
                    "data": [[2.0, 3.0, 4.0, 5.0, 6.0]],
                    "features": ["f1", "f2", "f3", "f4", "f5"]
                }
            ]
        }
        
        response = requests.post(f"{self.BASE_URL}/predict/batch", json=payload)
        assert response.status_code == 200
        
        data = response.json()
        assert "predictions" in data
        assert len(data["predictions"]) == 2
    
    def test_versioned_api(self):
        """Test versioned API endpoints"""
        payload = {
            "data": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "features": ["f1", "f2", "f3", "f4", "f5"]
        }
        
        # Test v1 endpoint
        response = requests.post(f"{self.BASE_URL}/v1/predict", json=payload)
        assert response.status_code == 200
        
        # Test v2 endpoint
        response = requests.post(f"{self.BASE_URL}/v2/predict", json=payload)
        assert response.status_code == 200
    def test_cache_operations(self):
        """Test cache operations"""
        # Get cache stats
        response = requests.get(f"{self.BASE_URL}/cache/stats")
        assert response.status_code == 200
        
        # Clear cache
        response = requests.post(f"{self.BASE_URL}/cache/clear")
        assert response.status_code == 200
    
    def test_model_reload(self):
        """Test model reload functionality"""
        response = requests.post(f"{self.BASE_URL}/model/reload")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
    
    def test_deployment_api_health(self):
        """Test deployment API health"""
        response = requests.get(f"{self.DEPLOYMENT_API_URL}/")
        assert response.status_code == 200
        
        data = response.json()
        assert data["service"] == "Model Deployment API"
    
    def test_list_models(self):
        """Test listing available models"""
        response = requests.get(f"{self.DEPLOYMENT_API_URL}/models")
        assert response.status_code == 200
        
        data = response.json()
        assert "models" in data
    
    @pytest.mark.asyncio
    async def test_concurrent_predictions(self):
        """Test concurrent prediction requests"""
        payload = {
            "data": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "features": ["f1", "f2", "f3", "f4", "f5"]
        }
        
        async with httpx.AsyncClient() as client:
            tasks = []
            for _ in range(10):
                task = client.post(f"{self.BASE_URL}/predict", json=payload)
                tasks.append(task)
            
            responses = await asyncio.gather(*tasks)
            
            for response in responses:
                assert response.status_code == 200
                data = response.json()
                assert "predictions" in data

def run_load_test():
    """Simple load test"""
    import concurrent.futures
    import time
    
    def make_request():
        payload = {
            "data": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "features": ["f1", "f2", "f3", "f4", "f5"]
        }
        
        start_time = time.time()
        response = requests.post("http://localhost:8000/predict", json=payload)
        end_time = time.time()
        
        return {
            "status_code": response.status_code,
            "response_time": end_time - start_time,
            "success": response.status_code == 200
        }
    
    print("Running load test with 50 concurrent requests...")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(make_request) for _ in range(50)]
        results = [future.result() for future in concurrent.futures.as_completed(futures)]
    
    success_count = sum(1 for r in results if r["success"])
    avg_response_time = sum(r["response_time"] for r in results) / len(results)
    
    print(f"Success rate: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")
    print(f"Average response time: {avg_response_time:.3f}s")

if __name__ == "__main__":
    run_load_test()
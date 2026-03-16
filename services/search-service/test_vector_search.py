"""
Comprehensive test suite for Enhanced Vector Search Service
"""

import pytest
import asyncio
import numpy as np
import tempfile
import shutil
import os
from pathlib import Path
import json
from unittest.mock import Mock, AsyncMock, patch

# Import the modules to test
from vector_engine.faiss_engine import FAISSVectorEngine
from vector_engine.embedding_manager import EmbeddingManager

class TestFAISSVectorEngine:
    """Test suite for FAISS Vector Engine"""
    
    @pytest.fixture
    def temp_index_path(self):
        """Create temporary directory for index storage"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def vector_engine(self, temp_index_path):
        """Create vector engine instance for testing"""
        return FAISSVectorEngine(
            embedding_dim=384,
            index_type="flat",
            index_path=temp_index_path,
            use_gpu=False
        )
    
    def test_engine_initialization(self, vector_engine):
        """Test engine initialization"""
        assert vector_engine is not None
        assert vector_engine.embedding_dim == 384
        assert vector_engine.index_type == "flat"
        assert vector_engine.index is not None
    
    @pytest.mark.asyncio
    async def test_add_single_embedding(self, vector_engine):
        """Test adding a single embedding"""
        # Create test embedding
        embedding = np.random.rand(384).tolist()
        content_id = 1
        metadata = {"content_type": "text", "title": "Test Content"}
        
        # Add embedding
        success = await vector_engine.add_embedding(content_id, embedding, metadata)
        
        assert success is True
        assert vector_engine.index.ntotal == 1
        assert content_id in vector_engine.id_to_index_map
        assert str(content_id) in vector_engine.metadata_map
    
    @pytest.mark.asyncio
    async def test_add_batch_embeddings(self, vector_engine):
        """Test adding multiple embeddings in batch"""
        # Create test data
        embeddings_data = []
        for i in range(5):
            embeddings_data.append({
                "content_id": i + 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text", "title": f"Content {i+1}"}
            })
        
        # Add batch
        result = await vector_engine.add_embeddings_batch(embeddings_data)
        
        assert result["successful"] == 5
        assert result["failed"] == 0
        assert vector_engine.index.ntotal == 5
    
    @pytest.mark.asyncio
    async def test_similarity_search(self, vector_engine):
        """Test similarity search functionality"""
        # Add some test embeddings
        embeddings_data = []
        for i in range(10):
            embeddings_data.append({
                "content_id": i + 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text", "title": f"Content {i+1}"}
            })
        
        await vector_engine.add_embeddings_batch(embeddings_data)
        
        # Perform search
        query_embedding = np.random.rand(384).tolist()
        results = await vector_engine.search_similar(query_embedding, k=5)
        
        assert len(results) <= 5
        assert all("content_id" in result for result in results)
        assert all("similarity_score" in result for result in results)
    
    @pytest.mark.asyncio
    async def test_find_similar_content(self, vector_engine):
        """Test finding similar content to existing content"""
        # Add test embeddings
        embeddings_data = []
        for i in range(5):
            embeddings_data.append({
                "content_id": i + 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text", "title": f"Content {i+1}"}
            })
        
        await vector_engine.add_embeddings_batch(embeddings_data)
        
        # Find similar to content 1
        results = await vector_engine.find_similar_to_content(1, k=3)
        
        # Should return similar content but not the original
        assert len(results) <= 3
        assert all(result["content_id"] != 1 for result in results)
    
    @pytest.mark.asyncio
    async def test_content_type_filtering(self, vector_engine):
        """Test filtering by content type"""
        # Add mixed content types
        embeddings_data = [
            {
                "content_id": 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text", "title": "Text Content"}
            },
            {
                "content_id": 2,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "image", "title": "Image Content"}
            },
            {
                "content_id": 3,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text", "title": "Another Text"}
            }
        ]
        
        await vector_engine.add_embeddings_batch(embeddings_data)
        
        # Search with content type filter
        query_embedding = np.random.rand(384).tolist()
        results = await vector_engine.search_similar(
            query_embedding, k=5, content_type_filter="text"
        )
        
        # Should only return text content
        assert all(result["metadata"]["content_type"] == "text" for result in results)
    
    @pytest.mark.asyncio
    async def test_index_persistence(self, temp_index_path):
        """Test index saving and loading"""
        # Create engine and add data
        engine1 = FAISSVectorEngine(
            embedding_dim=384,
            index_type="flat",
            index_path=temp_index_path
        )
        
        embedding = np.random.rand(384).tolist()
        await engine1.add_embedding(1, embedding, {"title": "Test"})
        
        # Save index
        engine1._save_index()
        
        # Create new engine instance (should load existing index)
        engine2 = FAISSVectorEngine(
            embedding_dim=384,
            index_type="flat",
            index_path=temp_index_path
        )
        
        assert engine2.index.ntotal == 1
        assert 1 in engine2.id_to_index_map
    
    @pytest.mark.asyncio
    async def test_get_index_stats(self, vector_engine):
        """Test getting index statistics"""
        # Add some data
        embeddings_data = [
            {
                "content_id": i + 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {"content_type": "text"}
            }
            for i in range(3)
        ]
        
        await vector_engine.add_embeddings_batch(embeddings_data)
        
        # Get stats
        stats = await vector_engine.get_index_stats()
        
        assert "total_vectors" in stats
        assert "embedding_dimension" in stats
        assert "index_type" in stats
        assert stats["total_vectors"] == 3
        assert stats["embedding_dimension"] == 384

class TestEmbeddingManager:
    """Test suite for Embedding Manager"""
    
    @pytest.fixture
    def embedding_manager(self):
        """Create embedding manager instance for testing"""
        return EmbeddingManager(
            multimodal_service_url="http://localhost:8001",
            batch_size=2
        )
    
    @pytest.mark.asyncio
    async def test_generate_embedding_for_text_success(self, embedding_manager):
        """Test successful text embedding generation"""
        with patch('aiohttp.ClientSession.post') as mock_post:
            # Mock successful response
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={
                "result": {
                    "embeddings": {
                        "sentence_transformer": [0.1] * 384
                    }
                }
            })
            mock_post.return_value.__aenter__.return_value = mock_response
            
            # Test embedding generation
            embedding = await embedding_manager.generate_embedding_for_text("test text")
            
            assert embedding is not None
            assert len(embedding) == 384
            assert embedding_manager.stats["embeddings_generated"] == 1
    
    @pytest.mark.asyncio
    async def test_generate_embedding_for_text_failure(self, embedding_manager):
        """Test failed text embedding generation"""
        with patch('aiohttp.ClientSession.post') as mock_post:
            # Mock failed response
            mock_response = AsyncMock()
            mock_response.status = 500
            mock_response.text = AsyncMock(return_value="Internal Server Error")
            mock_post.return_value.__aenter__.return_value = mock_response
            
            # Test embedding generation
            embedding = await embedding_manager.generate_embedding_for_text("test text")
            
            assert embedding is None
            assert embedding_manager.stats["errors_encountered"] == 1
    
    @pytest.mark.asyncio
    async def test_health_check_healthy(self, embedding_manager):
        """Test health check when service is healthy"""
        with patch('aiohttp.ClientSession.get') as mock_get:
            # Mock healthy response
            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.json = AsyncMock(return_value={"status": "healthy"})
            mock_get.return_value.__aenter__.return_value = mock_response
            
            # Test health check
            health = await embedding_manager.health_check()
            
            assert health["status"] == "healthy"
            assert "multimodal_service" in health
    
    @pytest.mark.asyncio
    async def test_health_check_unhealthy(self, embedding_manager):
        """Test health check when service is unhealthy"""
        with patch('aiohttp.ClientSession.get') as mock_get:
            # Mock connection error
            mock_get.side_effect = Exception("Connection refused")
            
            # Test health check
            health = await embedding_manager.health_check()
            
            assert health["status"] == "unhealthy"
            assert "error" in health
    
    def test_get_stats(self, embedding_manager):
        """Test getting embedding manager statistics"""
        stats = asyncio.run(embedding_manager.get_stats())
        
        assert "multimodal_service_url" in stats
        assert "batch_size" in stats
        assert "stats" in stats
        assert stats["batch_size"] == 2
    
    def test_reset_stats(self, embedding_manager):
        """Test resetting statistics"""
        # Set some stats
        embedding_manager.stats["embeddings_generated"] = 5
        embedding_manager.stats["errors_encountered"] = 2
        
        # Reset stats
        embedding_manager.reset_stats()
        
        assert embedding_manager.stats["embeddings_generated"] == 0
        assert embedding_manager.stats["errors_encountered"] == 0

class TestIntegration:
    """Integration tests for the complete system"""
    
    @pytest.fixture
    def temp_index_path(self):
        """Create temporary directory for index storage"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def vector_engine(self, temp_index_path):
        """Create vector engine instance for testing"""
        return FAISSVectorEngine(
            embedding_dim=384,
            index_type="flat",
            index_path=temp_index_path
        )
    
    @pytest.fixture
    def embedding_manager(self):
        """Create embedding manager instance for testing"""
        return EmbeddingManager(multimodal_service_url="http://localhost:8001")
    
    @pytest.mark.asyncio
    async def test_end_to_end_workflow(self, vector_engine, embedding_manager):
        """Test complete workflow from embedding generation to search"""
        # Mock embedding generation
        with patch.object(embedding_manager, 'generate_query_embedding') as mock_generate:
            mock_generate.return_value = np.random.rand(384).tolist()
            
            # Add some test data
            embeddings_data = []
            for i in range(5):
                embeddings_data.append({
                    "content_id": i + 1,
                    "embedding": np.random.rand(384).tolist(),
                    "metadata": {
                        "content_type": "text",
                        "title": f"Document {i+1}",
                        "user_id": 1
                    }
                })
            
            # Add embeddings to index
            result = await vector_engine.add_embeddings_batch(embeddings_data)
            assert result["successful"] == 5
            
            # Generate query embedding
            query_embedding = await embedding_manager.generate_query_embedding("test query")
            assert query_embedding is not None
            
            # Perform search
            search_results = await vector_engine.search_similar(query_embedding, k=3)
            assert len(search_results) <= 3
            assert all("content_id" in result for result in search_results)
    
    @pytest.mark.asyncio
    async def test_different_index_types(self, temp_index_path):
        """Test different FAISS index types"""
        index_types = ["flat", "ivf", "hnsw"]
        
        for index_type in index_types:
            engine = FAISSVectorEngine(
                embedding_dim=384,
                index_type=index_type,
                index_path=f"{temp_index_path}_{index_type}"
            )
            
            # Add test data
            embedding = np.random.rand(384).tolist()
            success = await engine.add_embedding(1, embedding, {"title": "Test"})
            assert success is True
            
            # Test search
            query_embedding = np.random.rand(384).tolist()
            results = await engine.search_similar(query_embedding, k=1)
            assert len(results) == 1
    
    @pytest.mark.asyncio
    async def test_large_scale_operations(self, vector_engine):
        """Test operations with larger datasets"""
        # Add 100 embeddings
        embeddings_data = []
        for i in range(100):
            embeddings_data.append({
                "content_id": i + 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "text" if i % 2 == 0 else "image",
                    "title": f"Content {i+1}"
                }
            })
        
        # Add in batches
        batch_size = 20
        for i in range(0, len(embeddings_data), batch_size):
            batch = embeddings_data[i:i + batch_size]
            result = await vector_engine.add_embeddings_batch(batch)
            assert result["successful"] == len(batch)
        
        assert vector_engine.index.ntotal == 100
        
        # Test search with filtering
        query_embedding = np.random.rand(384).tolist()
        
        # Search all
        all_results = await vector_engine.search_similar(query_embedding, k=10)
        assert len(all_results) == 10
        
        # Search with content type filter
        text_results = await vector_engine.search_similar(
            query_embedding, k=10, content_type_filter="text"
        )
        assert all(r["metadata"]["content_type"] == "text" for r in text_results)
        
        # Test similar content search
        similar_results = await vector_engine.find_similar_to_content(1, k=5)
        assert len(similar_results) <= 5
        assert all(r["content_id"] != 1 for r in similar_results)

if __name__ == "__main__":
    # Run basic tests
    print("🧪 Running Vector Search Service Tests")
    print("=" * 50)
    
    # Test FAISS engine initialization
    try:
        temp_dir = tempfile.mkdtemp()
        engine = FAISSVectorEngine(
            embedding_dim=384,
            index_type="flat",
            index_path=temp_dir,
            use_gpu=False
        )
        print("✅ FAISS Engine initialization: PASSED")
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"❌ FAISS Engine initialization: FAILED - {str(e)}")
    
    # Test embedding manager
    try:
        manager = EmbeddingManager()
        stats = asyncio.run(manager.get_stats())
        print("✅ Embedding Manager initialization: PASSED")
        print(f"   Service URL: {stats['multimodal_service_url']}")
    except Exception as e:
        print(f"❌ Embedding Manager initialization: FAILED - {str(e)}")
    
    # Test basic operations
    try:
        temp_dir = tempfile.mkdtemp()
        engine = FAISSVectorEngine(embedding_dim=384, index_path=temp_dir)
        
        # Test adding embedding
        embedding = np.random.rand(384).tolist()
        success = asyncio.run(engine.add_embedding(1, embedding, {"title": "Test"}))
        assert success is True
        
        # Test search
        query = np.random.rand(384).tolist()
        results = asyncio.run(engine.search_similar(query, k=1))
        assert len(results) == 1
        
        print("✅ Basic operations: PASSED")
        shutil.rmtree(temp_dir)
    except Exception as e:
        print(f"❌ Basic operations: FAILED - {str(e)}")
    
    print("\n🎉 Basic tests completed!")
    print("Run 'pytest test_vector_search.py -v' for comprehensive testing")
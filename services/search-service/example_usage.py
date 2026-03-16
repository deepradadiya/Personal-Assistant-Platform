"""
Example usage of the Enhanced Vector Search Service
Demonstrates all major functionality including embedding management and search
"""

import asyncio
import aiohttp
import numpy as np
import json
import time
from typing import List, Dict, Any

class VectorSearchClient:
    """Client for interacting with the Vector Search Service"""
    
    def __init__(self, base_url: str = "http://localhost:8005"):
        self.base_url = base_url.rstrip('/')
        self.session = None
    
    async def __aenter__(self):
        self.session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.session:
            await self.session.close()
    
    async def health_check(self) -> Dict[str, Any]:
        """Check service health"""
        async with self.session.get(f"{self.base_url}/health") as response:
            return await response.json()
    
    async def add_embedding(self, content_id: int, embedding: List[float], metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Add a single embedding"""
        data = {
            "content_id": content_id,
            "embedding": embedding,
            "metadata": metadata or {}
        }
        
        async with self.session.post(f"{self.base_url}/embeddings/add", json=data) as response:
            return await response.json()
    
    async def add_embeddings_batch(self, embeddings_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Add multiple embeddings in batch"""
        data = {"embeddings": embeddings_data}
        
        async with self.session.post(f"{self.base_url}/embeddings/batch", json=data) as response:
            return await response.json()
    
    async def search_similarity(self, query_embedding: List[float], k: int = 10, 
                               content_type_filter: str = None, metadata_filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """Search using embedding similarity"""
        data = {
            "query_embedding": query_embedding,
            "k": k,
            "content_type_filter": content_type_filter,
            "metadata_filters": metadata_filters
        }
        
        async with self.session.post(f"{self.base_url}/search/similarity", json=data) as response:
            return await response.json()
    
    async def search_text(self, query: str, k: int = 10, 
                         content_type_filter: str = None, metadata_filters: Dict[str, Any] = None) -> Dict[str, Any]:
        """Search using text query"""
        data = {
            "query": query,
            "k": k,
            "content_type_filter": content_type_filter,
            "metadata_filters": metadata_filters
        }
        
        async with self.session.post(f"{self.base_url}/search/text", json=data) as response:
            return await response.json()
    
    async def find_similar_content(self, content_id: int, k: int = 10, content_type_filter: str = None) -> Dict[str, Any]:
        """Find similar content to a given item"""
        data = {
            "content_id": content_id,
            "k": k,
            "content_type_filter": content_type_filter
        }
        
        async with self.session.post(f"{self.base_url}/search/similar", json=data) as response:
            return await response.json()
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """Get index statistics"""
        async with self.session.get(f"{self.base_url}/index/stats") as response:
            return await response.json()
    
    async def rebuild_index(self) -> Dict[str, Any]:
        """Rebuild the index"""
        async with self.session.post(f"{self.base_url}/index/rebuild") as response:
            return await response.json()

async def demonstrate_basic_operations():
    """Demonstrate basic vector search operations"""
    print("🚀 Vector Search Service - Basic Operations Demo")
    print("=" * 60)
    
    async with VectorSearchClient() as client:
        # Health check
        print("1. Health Check")
        health = await client.health_check()
        print(f"   Service Status: {health.get('status', 'unknown')}")
        print(f"   Version: {health.get('version', 'unknown')}")
        
        # Add sample embeddings
        print("\n2. Adding Sample Embeddings")
        sample_data = [
            {
                "content_id": 1,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "text",
                    "title": "Introduction to Machine Learning",
                    "category": "education",
                    "user_id": 1
                }
            },
            {
                "content_id": 2,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "text",
                    "title": "Deep Learning Fundamentals",
                    "category": "education",
                    "user_id": 1
                }
            },
            {
                "content_id": 3,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "image",
                    "title": "Neural Network Diagram",
                    "category": "visualization",
                    "user_id": 2
                }
            },
            {
                "content_id": 4,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "text",
                    "title": "Natural Language Processing Guide",
                    "category": "education",
                    "user_id": 1
                }
            },
            {
                "content_id": 5,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "audio",
                    "title": "AI Podcast Episode 1",
                    "category": "podcast",
                    "user_id": 3
                }
            }
        ]
        
        # Add embeddings in batch
        batch_result = await client.add_embeddings_batch(sample_data)
        print(f"   Added {batch_result.get('result', {}).get('successful', 0)} embeddings")
        print(f"   Total vectors in index: {batch_result.get('result', {}).get('total_vectors', 0)}")
        
        # Get index statistics
        print("\n3. Index Statistics")
        stats = await client.get_index_stats()
        vector_stats = stats.get('vector_engine', {})
        print(f"   Index Type: {vector_stats.get('index_type', 'unknown')}")
        print(f"   Total Vectors: {vector_stats.get('total_vectors', 0)}")
        print(f"   Embedding Dimension: {vector_stats.get('embedding_dimension', 0)}")
        print(f"   Searches Performed: {vector_stats.get('stats', {}).get('searches_performed', 0)}")

async def demonstrate_search_operations():
    """Demonstrate different search operations"""
    print("\n🔍 Vector Search Service - Search Operations Demo")
    print("=" * 60)
    
    async with VectorSearchClient() as client:
        # Similarity search with embedding
        print("1. Similarity Search with Embedding")
        query_embedding = np.random.rand(384).tolist()
        similarity_results = await client.search_similarity(query_embedding, k=3)
        
        print(f"   Found {similarity_results.get('total_results', 0)} similar items:")
        for i, result in enumerate(similarity_results.get('results', [])[:3]):
            print(f"   {i+1}. Content ID: {result.get('content_id')}")
            print(f"      Similarity: {result.get('similarity_score', 0):.3f}")
            print(f"      Title: {result.get('metadata', {}).get('title', 'N/A')}")
        
        # Text search (requires multimodal service)
        print("\n2. Text Search (Note: Requires multimodal service)")
        try:
            text_results = await client.search_text("machine learning algorithms", k=3)
            print(f"   Query: 'machine learning algorithms'")
            print(f"   Found {text_results.get('total_results', 0)} results:")
            for i, result in enumerate(text_results.get('results', [])[:3]):
                print(f"   {i+1}. Content ID: {result.get('content_id')}")
                print(f"      Similarity: {result.get('similarity_score', 0):.3f}")
                print(f"      Title: {result.get('metadata', {}).get('title', 'N/A')}")
        except Exception as e:
            print(f"   Text search failed (expected if multimodal service not running): {str(e)}")
        
        # Find similar content
        print("\n3. Find Similar Content")
        similar_content = await client.find_similar_content(1, k=3)
        print(f"   Similar to Content ID 1:")
        print(f"   Found {similar_content.get('total_results', 0)} similar items:")
        for i, result in enumerate(similar_content.get('similar_content', [])[:3]):
            print(f"   {i+1}. Content ID: {result.get('content_id')}")
            print(f"      Similarity: {result.get('similarity_score', 0):.3f}")
            print(f"      Title: {result.get('metadata', {}).get('title', 'N/A')}")

async def demonstrate_filtering():
    """Demonstrate search filtering capabilities"""
    print("\n🎯 Vector Search Service - Filtering Demo")
    print("=" * 60)
    
    async with VectorSearchClient() as client:
        query_embedding = np.random.rand(384).tolist()
        
        # Filter by content type
        print("1. Filter by Content Type")
        text_only_results = await client.search_similarity(
            query_embedding, k=5, content_type_filter="text"
        )
        print(f"   Text content only: {text_only_results.get('total_results', 0)} results")
        for result in text_only_results.get('results', []):
            print(f"   - {result.get('metadata', {}).get('title', 'N/A')} (Type: {result.get('metadata', {}).get('content_type', 'N/A')})")
        
        # Filter by metadata
        print("\n2. Filter by Metadata")
        education_results = await client.search_similarity(
            query_embedding, k=5, metadata_filters={"category": "education"}
        )
        print(f"   Education category only: {education_results.get('total_results', 0)} results")
        for result in education_results.get('results', []):
            print(f"   - {result.get('metadata', {}).get('title', 'N/A')} (Category: {result.get('metadata', {}).get('category', 'N/A')})")
        
        # Combined filters
        print("\n3. Combined Filters")
        combined_results = await client.search_similarity(
            query_embedding, k=5, 
            content_type_filter="text",
            metadata_filters={"category": "education", "user_id": 1}
        )
        print(f"   Text + Education + User 1: {combined_results.get('total_results', 0)} results")
        for result in combined_results.get('results', []):
            metadata = result.get('metadata', {})
            print(f"   - {metadata.get('title', 'N/A')} (User: {metadata.get('user_id', 'N/A')})")

async def demonstrate_performance():
    """Demonstrate performance with larger dataset"""
    print("\n⚡ Vector Search Service - Performance Demo")
    print("=" * 60)
    
    async with VectorSearchClient() as client:
        # Add more embeddings for performance testing
        print("1. Adding Larger Dataset")
        large_dataset = []
        for i in range(100, 200):  # Add 100 more embeddings
            large_dataset.append({
                "content_id": i,
                "embedding": np.random.rand(384).tolist(),
                "metadata": {
                    "content_type": "text" if i % 2 == 0 else "image",
                    "title": f"Document {i}",
                    "category": "test_data",
                    "batch": i // 10
                }
            })
        
        # Add in smaller batches
        batch_size = 20
        total_added = 0
        for i in range(0, len(large_dataset), batch_size):
            batch = large_dataset[i:i + batch_size]
            result = await client.add_embeddings_batch(batch)
            total_added += result.get('result', {}).get('successful', 0)
        
        print(f"   Added {total_added} embeddings to index")
        
        # Performance test
        print("\n2. Performance Testing")
        query_embedding = np.random.rand(384).tolist()
        
        # Test different k values
        k_values = [5, 10, 20, 50]
        for k in k_values:
            start_time = time.time()
            results = await client.search_similarity(query_embedding, k=k)
            search_time = time.time() - start_time
            
            print(f"   k={k}: {search_time:.3f}s, {results.get('total_results', 0)} results")
        
        # Final statistics
        print("\n3. Final Index Statistics")
        stats = await client.get_index_stats()
        vector_stats = stats.get('vector_engine', {})
        print(f"   Total Vectors: {vector_stats.get('total_vectors', 0)}")
        print(f"   Searches Performed: {vector_stats.get('stats', {}).get('searches_performed', 0)}")
        print(f"   Index Type: {vector_stats.get('index_type', 'unknown')}")

async def main():
    """Run all demonstrations"""
    try:
        await demonstrate_basic_operations()
        await demonstrate_search_operations()
        await demonstrate_filtering()
        await demonstrate_performance()
        
        print("\n🎉 All demonstrations completed successfully!")
        print("\nNext Steps:")
        print("1. Start the multimodal service for text search functionality")
        print("2. Try uploading actual files using the /multimodal/process endpoint")
        print("3. Experiment with different index types (flat, ivf, hnsw, pq)")
        print("4. Monitor performance with the /index/stats endpoint")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {str(e)}")
        print("Make sure the vector search service is running on http://localhost:8005")

if __name__ == "__main__":
    asyncio.run(main())
"""
Advanced FAISS Vector Search Engine
Comprehensive vector search with multiple index types and optimization
"""

import faiss
import numpy as np
import pickle
import os
import json
import logging
from typing import List, Dict, Any, Optional, Tuple, Union
from sqlalchemy.orm import Session
from datetime import datetime
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

class FAISSVectorEngine:
    """
    Advanced FAISS-based vector search engine with multiple index types,
    batch processing, and comprehensive search capabilities
    """
    
    def __init__(
        self,
        embedding_dim: int = 384,
        index_type: str = "flat",
        index_path: str = "/tmp/faiss_vector_index",
        nlist: int = 100,
        nprobe: int = 10,
        use_gpu: bool = False
    ):
        self.embedding_dim = embedding_dim
        self.index_type = index_type
        self.index_path = Path(index_path)
        self.nlist = nlist
        self.nprobe = nprobe
        self.use_gpu = use_gpu
        
        # Thread safety
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=4)
        
        # Index and mappings
        self.index = None
        self.content_id_map = {}  # Maps FAISS index position to content_id
        self.id_to_index_map = {}  # Maps content_id to FAISS index position
        self.metadata_map = {}  # Maps content_id to metadata
        
        # Statistics
        self.stats = {
            "total_vectors": 0,
            "last_updated": None,
            "index_builds": 0,
            "searches_performed": 0
        }
        
        # Initialize index
        self._initialize_index()
        self._load_index()
    
    def _initialize_index(self):
        """Initialize FAISS index based on type"""
        try:
            if self.index_type == "flat":
                # Exact search using L2 distance
                self.index = faiss.IndexFlatL2(self.embedding_dim)
            elif self.index_type == "ivf":
                # Inverted file index for faster approximate search
                quantizer = faiss.IndexFlatL2(self.embedding_dim)
                self.index = faiss.IndexIVFFlat(quantizer, self.embedding_dim, self.nlist)
            elif self.index_type == "hnsw":
                # Hierarchical Navigable Small World for very fast search
                self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
                self.index.hnsw.efConstruction = 200
                self.index.hnsw.efSearch = 128
            elif self.index_type == "pq":
                # Product Quantization for memory efficiency
                self.index = faiss.IndexPQ(self.embedding_dim, 8, 8)
            else:
                # Default to flat index
                self.index = faiss.IndexFlatL2(self.embedding_dim)
            
            # GPU support
            if self.use_gpu and faiss.get_num_gpus() > 0:
                self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, self.index)
                logger.info("Using GPU acceleration for FAISS")
            
            logger.info(f"Initialized {self.index_type} FAISS index with dimension {self.embedding_dim}")
            
        except Exception as e:
            logger.error(f"Error initializing FAISS index: {str(e)}")
            # Fallback to simple flat index
            self.index = faiss.IndexFlatL2(self.embedding_dim)
    
    def _load_index(self):
        """Load existing FAISS index and mappings from disk"""
        try:
            index_file = self.index_path / "index.faiss"
            mapping_file = self.index_path / "mappings.pkl"
            metadata_file = self.index_path / "metadata.json"
            
            if index_file.exists() and mapping_file.exists():
                # Load FAISS index
                if self.use_gpu and faiss.get_num_gpus() > 0:
                    # Load to CPU first, then transfer to GPU
                    cpu_index = faiss.read_index(str(index_file))
                    self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, cpu_index)
                else:
                    self.index = faiss.read_index(str(index_file))
                
                # Load mappings
                with open(mapping_file, 'rb') as f:
                    mapping_data = pickle.load(f)
                    self.content_id_map = mapping_data.get('content_id_map', {})
                    self.id_to_index_map = mapping_data.get('id_to_index_map', {})
                
                # Load metadata
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        data = json.load(f)
                        self.metadata_map = data.get('metadata_map', {})
                        self.stats = data.get('stats', self.stats)
                
                # Set nprobe for IVF index
                if hasattr(self.index, 'nprobe'):
                    self.index.nprobe = self.nprobe
                
                logger.info(f"Loaded FAISS index with {self.index.ntotal} vectors")
                
        except Exception as e:
            logger.error(f"Error loading FAISS index: {str(e)}")
            self._initialize_index()
    
    def _save_index(self):
        """Save FAISS index and mappings to disk"""
        try:
            # Create directory if it doesn't exist
            self.index_path.mkdir(parents=True, exist_ok=True)
            
            index_file = self.index_path / "index.faiss"
            mapping_file = self.index_path / "mappings.pkl"
            metadata_file = self.index_path / "metadata.json"
            
            # Save FAISS index (move to CPU if on GPU)
            if self.use_gpu and hasattr(self.index, 'index'):
                cpu_index = faiss.index_gpu_to_cpu(self.index)
                faiss.write_index(cpu_index, str(index_file))
            else:
                faiss.write_index(self.index, str(index_file))
            
            # Save mappings
            mapping_data = {
                'content_id_map': self.content_id_map,
                'id_to_index_map': self.id_to_index_map
            }
            with open(mapping_file, 'wb') as f:
                pickle.dump(mapping_data, f)
            
            # Save metadata and stats
            self.stats['last_updated'] = datetime.now().isoformat()
            self.stats['total_vectors'] = self.index.ntotal
            
            metadata_data = {
                'metadata_map': self.metadata_map,
                'stats': self.stats
            }
            with open(metadata_file, 'w') as f:
                json.dump(metadata_data, f, indent=2)
            
            logger.info(f"Saved FAISS index with {self.index.ntotal} vectors")
            
        except Exception as e:
            logger.error(f"Error saving FAISS index: {str(e)}")
    
    async def add_embedding(
        self,
        content_id: int,
        embedding: Union[List[float], np.ndarray],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Add a single embedding to the index"""
        try:
            with self._lock:
                # Convert to numpy array and normalize
                if isinstance(embedding, list):
                    embedding = np.array(embedding, dtype=np.float32)
                
                # Ensure correct shape
                if embedding.ndim == 1:
                    embedding = embedding.reshape(1, -1)
                
                # Normalize for cosine similarity
                embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
                
                # Check if content already exists
                if content_id in self.id_to_index_map:
                    logger.warning(f"Content {content_id} already exists in index")
                    return False
                
                # Add to FAISS index
                current_index = self.index.ntotal
                self.index.add(embedding)
                
                # Update mappings
                self.content_id_map[current_index] = content_id
                self.id_to_index_map[content_id] = current_index
                
                # Store metadata
                if metadata:
                    self.metadata_map[str(content_id)] = metadata
                
                # Auto-save periodically
                if current_index % 100 == 0:
                    await asyncio.get_event_loop().run_in_executor(
                        self._executor, self._save_index
                    )
                
                return True
                
        except Exception as e:
            logger.error(f"Error adding embedding for content {content_id}: {str(e)}")
            return False
    
    async def add_embeddings_batch(
        self,
        embeddings_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Add multiple embeddings in batch for efficiency"""
        try:
            with self._lock:
                successful = 0
                failed = 0
                
                # Prepare batch data
                embeddings_list = []
                content_ids = []
                metadata_list = []
                
                for item in embeddings_data:
                    content_id = item.get('content_id')
                    embedding = item.get('embedding')
                    metadata = item.get('metadata', {})
                    
                    if content_id is None or embedding is None:
                        failed += 1
                        continue
                    
                    # Skip if already exists
                    if content_id in self.id_to_index_map:
                        failed += 1
                        continue
                    
                    # Convert and normalize embedding
                    if isinstance(embedding, list):
                        embedding = np.array(embedding, dtype=np.float32)
                    
                    embedding = embedding / np.linalg.norm(embedding)
                    
                    embeddings_list.append(embedding)
                    content_ids.append(content_id)
                    metadata_list.append(metadata)
                
                if not embeddings_list:
                    return {"successful": 0, "failed": failed, "message": "No valid embeddings to add"}
                
                # Convert to batch array
                batch_embeddings = np.vstack(embeddings_list)
                
                # Add to FAISS index
                start_index = self.index.ntotal
                self.index.add(batch_embeddings)
                
                # Update mappings
                for i, content_id in enumerate(content_ids):
                    faiss_index = start_index + i
                    self.content_id_map[faiss_index] = content_id
                    self.id_to_index_map[content_id] = faiss_index
                    
                    # Store metadata
                    if metadata_list[i]:
                        self.metadata_map[str(content_id)] = metadata_list[i]
                
                successful = len(content_ids)
                
                # Save index
                await asyncio.get_event_loop().run_in_executor(
                    self._executor, self._save_index
                )
                
                return {
                    "successful": successful,
                    "failed": failed,
                    "total_vectors": self.index.ntotal
                }
                
        except Exception as e:
            logger.error(f"Error in batch embedding addition: {str(e)}")
            return {"successful": 0, "failed": len(embeddings_data), "error": str(e)}
    
    async def search_similar(
        self,
        query_embedding: Union[List[float], np.ndarray],
        k: int = 10,
        content_type_filter: Optional[str] = None,
        metadata_filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar embeddings"""
        try:
            with self._lock:
                if self.index.ntotal == 0:
                    return []
                
                # Convert and normalize query embedding
                if isinstance(query_embedding, list):
                    query_embedding = np.array(query_embedding, dtype=np.float32)
                
                if query_embedding.ndim == 1:
                    query_embedding = query_embedding.reshape(1, -1)
                
                query_embedding = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
                
                # Search in FAISS index
                search_k = min(k * 3, self.index.ntotal)  # Get more candidates for filtering
                distances, indices = self.index.search(query_embedding, search_k)
                
                results = []
                for distance, idx in zip(distances[0], indices[0]):
                    if idx == -1:  # Invalid index
                        continue
                    
                    content_id = self.content_id_map.get(idx)
                    if content_id is None:
                        continue
                    
                    # Get metadata
                    metadata = self.metadata_map.get(str(content_id), {})
                    
                    # Apply content type filter
                    if content_type_filter and metadata.get('content_type') != content_type_filter:
                        continue
                    
                    # Apply metadata filters
                    if metadata_filters:
                        skip = False
                        for key, value in metadata_filters.items():
                            if metadata.get(key) != value:
                                skip = True
                                break
                        if skip:
                            continue
                    
                    # Convert distance to similarity score (for L2 distance)
                    similarity_score = 1.0 / (1.0 + distance)
                    
                    results.append({
                        'content_id': content_id,
                        'similarity_score': float(similarity_score),
                        'distance': float(distance),
                        'metadata': metadata
                    })
                    
                    if len(results) >= k:
                        break
                
                # Update stats
                self.stats['searches_performed'] += 1
                
                return results
                
        except Exception as e:
            logger.error(f"Error in similarity search: {str(e)}")
            return []
    
    async def find_similar_to_content(
        self,
        content_id: int,
        k: int = 10,
        content_type_filter: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Find content similar to a given content item"""
        try:
            with self._lock:
                if content_id not in self.id_to_index_map:
                    return []
                
                # Get the content's vector from the index
                faiss_idx = self.id_to_index_map[content_id]
                
                # Reconstruct the vector
                if hasattr(self.index, 'reconstruct'):
                    content_vector = self.index.reconstruct(faiss_idx)
                else:
                    # For indexes that don't support reconstruction, we need to store vectors separately
                    logger.warning("Index doesn't support vector reconstruction")
                    return []
                
                content_vector = content_vector.reshape(1, -1)
                
                # Search for similar vectors
                search_k = min(k + 1, self.index.ntotal)  # +1 to exclude the original
                distances, indices = self.index.search(content_vector, search_k)
                
                results = []
                for distance, idx in zip(distances[0], indices[0]):
                    if idx == -1:
                        continue
                    
                    similar_content_id = self.content_id_map.get(idx)
                    if similar_content_id is None or similar_content_id == content_id:
                        continue  # Skip the original content
                    
                    # Get metadata
                    metadata = self.metadata_map.get(str(similar_content_id), {})
                    
                    # Apply content type filter
                    if content_type_filter and metadata.get('content_type') != content_type_filter:
                        continue
                    
                    # Convert distance to similarity score
                    similarity_score = 1.0 / (1.0 + distance)
                    
                    results.append({
                        'content_id': similar_content_id,
                        'similarity_score': float(similarity_score),
                        'distance': float(distance),
                        'metadata': metadata
                    })
                    
                    if len(results) >= k:
                        break
                
                return results
                
        except Exception as e:
            logger.error(f"Error finding similar content to {content_id}: {str(e)}")
            return []
    
    async def remove_embedding(self, content_id: int) -> bool:
        """Remove an embedding from the index"""
        try:
            with self._lock:
                if content_id not in self.id_to_index_map:
                    return False
                
                # Note: FAISS doesn't support direct removal
                # We mark it as removed and rebuild periodically
                faiss_idx = self.id_to_index_map[content_id]
                
                # Remove from mappings
                del self.id_to_index_map[content_id]
                del self.content_id_map[faiss_idx]
                
                # Remove metadata
                if str(content_id) in self.metadata_map:
                    del self.metadata_map[str(content_id)]
                
                logger.info(f"Marked content {content_id} for removal from index")
                return True
                
        except Exception as e:
            logger.error(f"Error removing embedding for content {content_id}: {str(e)}")
            return False
    
    async def rebuild_index(self, embeddings_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Rebuild the entire index from scratch"""
        try:
            with self._lock:
                # Initialize new index
                self._initialize_index()
                self.content_id_map = {}
                self.id_to_index_map = {}
                self.metadata_map = {}
                
                # Add all embeddings in batch
                result = await self.add_embeddings_batch(embeddings_data)
                
                # Update stats
                self.stats['index_builds'] += 1
                self.stats['last_updated'] = datetime.now().isoformat()
                
                # Save the rebuilt index
                await asyncio.get_event_loop().run_in_executor(
                    self._executor, self._save_index
                )
                
                logger.info(f"Rebuilt index with {self.index.ntotal} vectors")
                
                return {
                    "status": "rebuilt",
                    "total_vectors": self.index.ntotal,
                    "successful": result.get("successful", 0),
                    "failed": result.get("failed", 0)
                }
                
        except Exception as e:
            logger.error(f"Error rebuilding index: {str(e)}")
            return {"status": "error", "error": str(e)}
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """Get comprehensive index statistics"""
        try:
            with self._lock:
                return {
                    "index_type": self.index_type,
                    "embedding_dimension": self.embedding_dim,
                    "total_vectors": self.index.ntotal if self.index else 0,
                    "content_mappings": len(self.content_id_map),
                    "metadata_entries": len(self.metadata_map),
                    "use_gpu": self.use_gpu,
                    "gpu_available": faiss.get_num_gpus() > 0,
                    "stats": self.stats,
                    "index_parameters": {
                        "nlist": self.nlist,
                        "nprobe": self.nprobe
                    }
                }
        except Exception as e:
            logger.error(f"Error getting index stats: {str(e)}")
            return {"error": str(e)}
    
    async def optimize_index(self) -> Dict[str, Any]:
        """Optimize the index for better performance"""
        try:
            with self._lock:
                if self.index_type == "ivf" and hasattr(self.index, 'train'):
                    # Train IVF index if not already trained
                    if not self.index.is_trained and self.index.ntotal > 0:
                        # Get all vectors for training
                        all_vectors = []
                        for i in range(self.index.ntotal):
                            if hasattr(self.index, 'reconstruct'):
                                vector = self.index.reconstruct(i)
                                all_vectors.append(vector)
                        
                        if all_vectors:
                            training_data = np.vstack(all_vectors)
                            self.index.train(training_data)
                            logger.info("Trained IVF index")
                
                # Save optimized index
                await asyncio.get_event_loop().run_in_executor(
                    self._executor, self._save_index
                )
                
                return {
                    "status": "optimized",
                    "index_trained": getattr(self.index, 'is_trained', True)
                }
                
        except Exception as e:
            logger.error(f"Error optimizing index: {str(e)}")
            return {"status": "error", "error": str(e)}
    
    def __del__(self):
        """Cleanup resources"""
        try:
            if hasattr(self, '_executor'):
                self._executor.shutdown(wait=False)
        except:
            pass
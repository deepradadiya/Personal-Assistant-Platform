import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer
import json
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content

class VectorSearchEngine:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", index_path: str = "/tmp/faiss_index"):
        self.model_name = model_name
        self.index_path = index_path
        self.embedding_model = SentenceTransformer(model_name)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()
        
        # FAISS index
        self.index = None
        self.content_id_map = {}  # Maps FAISS index position to content_id
        self.id_to_index_map = {}  # Maps content_id to FAISS index position
        
        # Load existing index if available
        self._load_index()
    
    def _load_index(self):
        """Load existing FAISS index from disk"""
        try:
            if os.path.exists(f"{self.index_path}.index"):
                self.index = faiss.read_index(f"{self.index_path}.index")
                
                # Load content ID mappings
                with open(f"{self.index_path}.mapping", 'rb') as f:
                    mapping_data = pickle.load(f)
                    self.content_id_map = mapping_data['content_id_map']
                    self.id_to_index_map = mapping_data['id_to_index_map']
                
                print(f"Loaded FAISS index with {self.index.ntotal} vectors")
        except Exception as e:
            print(f"Could not load existing index: {e}")
            self._initialize_empty_index()
    
    def _initialize_empty_index(self):
        """Initialize empty FAISS index"""
        self.index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        self.content_id_map = {}
        self.id_to_index_map = {}
    
    def _save_index(self):
        """Save FAISS index to disk"""
        try:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            
            # Save FAISS index
            faiss.write_index(self.index, f"{self.index_path}.index")
            
            # Save content ID mappings
            mapping_data = {
                'content_id_map': self.content_id_map,
                'id_to_index_map': self.id_to_index_map
            }
            with open(f"{self.index_path}.mapping", 'wb') as f:
                pickle.dump(mapping_data, f)
                
        except Exception as e:
            print(f"Could not save index: {e}")
    
    async def add_content_to_index(self, content_id: int, text: str, embeddings: Optional[List[float]] = None):
        """Add content to the vector index"""
        if self.index is None:
            self._initialize_empty_index()
        
        # Generate embeddings if not provided
        if embeddings is None:
            embeddings = self.embedding_model.encode([text])[0]
        
        # Normalize for cosine similarity
        embeddings = np.array(embeddings, dtype=np.float32)
        embeddings = embeddings / np.linalg.norm(embeddings)
        
        # Add to FAISS index
        current_index = self.index.ntotal
        self.index.add(embeddings.reshape(1, -1))
        
        # Update mappings
        self.content_id_map[current_index] = content_id
        self.id_to_index_map[content_id] = current_index
        
        # Save index periodically
        if current_index % 100 == 0:
            self._save_index()
    
    async def search(self, query: str, content_type: Optional[str] = None, limit: int = 10, db: Session = None) -> List[Dict[str, Any]]:
        """Search for similar content using vector similarity"""
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        
        # Search in FAISS index
        search_limit = min(limit * 5, self.index.ntotal)  # Get more candidates for filtering
        scores, indices = self.index.search(query_embedding.reshape(1, -1), search_limit)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx == -1:  # FAISS returns -1 for invalid indices
                continue
                
            content_id = self.content_id_map.get(idx)
            if content_id is None:
                continue
            
            # Get content details from database
            if db:
                content = db.query(Content).filter(Content.id == content_id).first()
                if content:
                    # Filter by content type if specified
                    if content_type and content.content_type != content_type:
                        continue
                    
                    results.append({
                        'content_id': content_id,
                        'title': content.title,
                        'description': content.description,
                        'content_type': content.content_type,
                        'similarity_score': float(score),
                        'created_at': content.created_at.isoformat() if content.created_at else None
                    })
            else:
                results.append({
                    'content_id': content_id,
                    'similarity_score': float(score)
                })
            
            if len(results) >= limit:
                break
        
        return results
    
    async def find_similar(self, content_id: int, limit: int = 10, db: Session = None) -> List[Dict[str, Any]]:
        """Find content similar to a given content item"""
        if content_id not in self.id_to_index_map:
            return []
        
        # Get the content's vector from the index
        faiss_idx = self.id_to_index_map[content_id]
        content_vector = self.index.reconstruct(faiss_idx)
        
        # Search for similar vectors
        search_limit = min(limit + 1, self.index.ntotal)  # +1 to exclude the original content
        scores, indices = self.index.search(content_vector.reshape(1, -1), search_limit)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
                
            similar_content_id = self.content_id_map.get(idx)
            if similar_content_id is None or similar_content_id == content_id:
                continue  # Skip the original content
            
            # Get content details from database
            if db:
                content = db.query(Content).filter(Content.id == similar_content_id).first()
                if content:
                    results.append({
                        'content_id': similar_content_id,
                        'title': content.title,
                        'description': content.description,
                        'content_type': content.content_type,
                        'similarity_score': float(score),
                        'created_at': content.created_at.isoformat() if content.created_at else None
                    })
            else:
                results.append({
                    'content_id': similar_content_id,
                    'similarity_score': float(score)
                })
            
            if len(results) >= limit:
                break
        
        return results
    
    async def rebuild_index(self, db: Session) -> Dict[str, Any]:
        """Rebuild the entire vector index from database"""
        # Initialize new index
        self._initialize_empty_index()
        
        # Get all content from database
        contents = db.query(Content).all()
        
        processed_count = 0
        error_count = 0
        
        for content in contents:
            try:
                # Prepare text for embedding
                text_parts = []
                if content.title:
                    text_parts.append(content.title)
                if content.description:
                    text_parts.append(content.description)
                
                # Add metadata text if available
                if content.metadata:
                    metadata = content.metadata if isinstance(content.metadata, dict) else json.loads(content.metadata)
                    for key, value in metadata.items():
                        if isinstance(value, str):
                            text_parts.append(value)
                
                text = " ".join(text_parts) if text_parts else f"content_{content.id}"
                
                # Check if embeddings already exist
                existing_embeddings = None
                if content.embeddings:
                    try:
                        existing_embeddings = json.loads(content.embeddings) if isinstance(content.embeddings, str) else content.embeddings
                    except:
                        pass
                
                # Add to index
                await self.add_content_to_index(content.id, text, existing_embeddings)
                processed_count += 1
                
            except Exception as e:
                print(f"Error processing content {content.id}: {e}")
                error_count += 1
        
        # Save the final index
        self._save_index()
        
        return {
            "total_content": len(contents),
            "processed": processed_count,
            "errors": error_count,
            "index_size": self.index.ntotal if self.index else 0
        }
    
    async def generate_embeddings_for_content(self, content_id: int, db: Session) -> Dict[str, Any]:
        """Generate and store embeddings for a specific content item"""
        content = db.query(Content).filter(Content.id == content_id).first()
        if not content:
            raise ValueError(f"Content {content_id} not found")
        
        # Prepare text
        text_parts = []
        if content.title:
            text_parts.append(content.title)
        if content.description:
            text_parts.append(content.description)
        
        text = " ".join(text_parts) if text_parts else f"content_{content.id}"
        
        # Generate embeddings
        embeddings = self.embedding_model.encode([text])[0].tolist()
        
        # Store embeddings in database
        content.embeddings = json.dumps(embeddings)
        db.commit()
        
        # Add to search index
        await self.add_content_to_index(content_id, text, embeddings)
        
        return {
            "content_id": content_id,
            "embeddings_generated": True,
            "embedding_dimension": len(embeddings),
            "text_processed": text[:100] + "..." if len(text) > 100 else text
        }
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector index"""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "embedding_dimension": self.embedding_dim,
            "model_name": self.model_name,
            "index_type": "FAISS IndexFlatIP",
            "content_mappings": len(self.content_id_map)
        }
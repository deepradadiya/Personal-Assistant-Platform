from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from .vector_search import VectorSearchEngine
from .text_search import TextSearchEngine
import numpy as np

class HybridSearchEngine:
    def __init__(self, vector_search: VectorSearchEngine, text_search: TextSearchEngine):
        self.vector_search = vector_search
        self.text_search = text_search
        self.vector_weight = 0.6
        self.text_weight = 0.4
    
    async def search(self, query: str, content_type: Optional[str] = None, user_id: Optional[int] = None, 
                    limit: int = 10, db: Session = None) -> List[Dict[str, Any]]:
        """Perform hybrid search combining vector and text search"""
        
        # Get results from both search engines
        vector_results = await self.vector_search.search(
            query=query,
            content_type=content_type,
            limit=limit * 2,  # Get more candidates
            db=db
        )
        
        text_results = await self.text_search.search(
            query=query,
            content_type=content_type,
            limit=limit * 2,  # Get more candidates
            db=db
        )
        
        # Combine and rank results
        combined_results = self._combine_results(vector_results, text_results, query, user_id)
        
        # Apply personalization if user_id is provided
        if user_id and db:
            combined_results = await self._apply_personalization(combined_results, user_id, db)
        
        # Sort by final score and return top results
        combined_results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return combined_results[:limit]
    
    def _combine_results(self, vector_results: List[Dict], text_results: List[Dict], 
                        query: str, user_id: Optional[int]) -> List[Dict[str, Any]]:
        """Combine results from vector and text search with weighted scoring"""
        
        # Create a map of content_id to results
        all_results = {}
        
        # Process vector search results
        vector_scores = [r['similarity_score'] for r in vector_results]
        vector_scores_normalized = self._normalize_scores(vector_scores)
        
        for i, result in enumerate(vector_results):
            content_id = result['content_id']
            normalized_score = vector_scores_normalized[i] if i < len(vector_scores_normalized) else 0.0
            
            all_results[content_id] = {
                **result,
                'vector_score': result['similarity_score'],
                'vector_score_normalized': normalized_score,
                'text_score': 0.0,
                'text_score_normalized': 0.0,
                'source': 'vector'
            }
        
        # Process text search results
        text_scores = [r['relevance_score'] for r in text_results]
        text_scores_normalized = self._normalize_scores(text_scores)
        
        for i, result in enumerate(text_results):
            content_id = result['content_id']
            normalized_score = text_scores_normalized[i] if i < len(text_scores_normalized) else 0.0
            
            if content_id in all_results:
                # Update existing result with text scores
                all_results[content_id]['text_score'] = result['relevance_score']
                all_results[content_id]['text_score_normalized'] = normalized_score
                all_results[content_id]['source'] = 'both'
                if 'match_details' in result:
                    all_results[content_id]['match_details'] = result['match_details']
            else:
                # Add new result from text search
                all_results[content_id] = {
                    **result,
                    'vector_score': 0.0,
                    'vector_score_normalized': 0.0,
                    'text_score': result['relevance_score'],
                    'text_score_normalized': normalized_score,
                    'source': 'text'
                }
        
        # Calculate final scores
        final_results = []
        for content_id, result in all_results.items():
            final_score = (
                self.vector_weight * result['vector_score_normalized'] +
                self.text_weight * result['text_score_normalized']
            )
            
            # Boost score if found by both methods
            if result['source'] == 'both':
                final_score *= 1.2
            
            result['final_score'] = final_score
            final_results.append(result)
        
        return final_results
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to 0-1 range using min-max normalization"""
        if not scores or len(scores) == 1:
            return [1.0] * len(scores)
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            return [0.5] * len(scores)
        
        return [(score - min_score) / (max_score - min_score) for score in scores]
    
    async def _apply_personalization(self, results: List[Dict], user_id: int, db: Session) -> List[Dict]:
        """Apply personalization based on user history and preferences"""
        try:
            from shared.models import UserInteraction, Content
            
            # Get user's interaction history
            user_interactions = db.query(UserInteraction).filter(
                UserInteraction.user_id == user_id
            ).all()
            
            if not user_interactions:
                return results
            
            # Calculate user preferences
            content_type_preferences = {}
            interaction_weights = {'view': 1.0, 'like': 2.0, 'share': 3.0, 'download': 2.5}
            
            for interaction in user_interactions:
                content = db.query(Content).filter(Content.id == interaction.content_id).first()
                if content:
                    content_type = content.content_type
                    weight = interaction_weights.get(interaction.interaction_type, 1.0)
                    
                    if interaction.rating:
                        weight *= (interaction.rating / 5.0)
                    
                    content_type_preferences[content_type] = content_type_preferences.get(content_type, 0) + weight
            
            # Normalize preferences
            if content_type_preferences:
                total_preference = sum(content_type_preferences.values())
                for content_type in content_type_preferences:
                    content_type_preferences[content_type] /= total_preference
            
            # Apply personalization boost
            for result in results:
                content_type = result.get('content_type')
                if content_type and content_type in content_type_preferences:
                    preference_boost = content_type_preferences[content_type]
                    result['final_score'] *= (1 + preference_boost * 0.3)  # Up to 30% boost
                    result['personalization_boost'] = preference_boost
                else:
                    result['personalization_boost'] = 0.0
            
        except Exception as e:
            print(f"Error applying personalization: {e}")
        
        return results
    
    async def search_with_filters(self, query: str, filters: Dict[str, Any], 
                                 limit: int = 10, db: Session = None) -> List[Dict[str, Any]]:
        """Search with additional filters"""
        
        # Extract filter parameters
        content_type = filters.get('content_type')
        user_id = filters.get('user_id')
        date_range = filters.get('date_range')
        metadata_filters = filters.get('metadata', {})
        
        # Perform hybrid search
        results = await self.search(
            query=query,
            content_type=content_type,
            user_id=user_id,
            limit=limit * 2,  # Get more for filtering
            db=db
        )
        
        # Apply additional filters
        filtered_results = []
        
        for result in results:
            # Apply date range filter
            if date_range and 'created_at' in result:
                # Implement date filtering logic here
                pass
            
            # Apply metadata filters
            if metadata_filters:
                # Get full content to check metadata
                content = db.query(Content).filter(Content.id == result['content_id']).first()
                if content and content.metadata:
                    content_metadata = content.metadata
                    if isinstance(content_metadata, str):
                        import json
                        content_metadata = json.loads(content_metadata)
                    
                    # Check if all metadata filters match
                    matches_metadata = True
                    for key, value in metadata_filters.items():
                        if key not in content_metadata or content_metadata[key] != value:
                            matches_metadata = False
                            break
                    
                    if not matches_metadata:
                        continue
            
            filtered_results.append(result)
            
            if len(filtered_results) >= limit:
                break
        
        return filtered_results
    
    async def get_search_analytics(self, query: str, db: Session = None) -> Dict[str, Any]:
        """Get analytics about search results"""
        
        # Get results from both engines
        vector_results = await self.vector_search.search(query, limit=50, db=db)
        text_results = await self.text_search.search(query, limit=50, db=db)
        
        # Calculate overlap
        vector_ids = set(r['content_id'] for r in vector_results)
        text_ids = set(r['content_id'] for r in text_results)
        overlap_ids = vector_ids.intersection(text_ids)
        
        # Content type distribution
        all_results = vector_results + text_results
        content_types = {}
        for result in all_results:
            content_type = result.get('content_type', 'unknown')
            content_types[content_type] = content_types.get(content_type, 0) + 1
        
        return {
            'query': query,
            'vector_results_count': len(vector_results),
            'text_results_count': len(text_results),
            'overlap_count': len(overlap_ids),
            'overlap_percentage': len(overlap_ids) / max(len(vector_ids), 1) * 100,
            'content_type_distribution': content_types,
            'search_weights': {
                'vector_weight': self.vector_weight,
                'text_weight': self.text_weight
            }
        }
    
    def update_weights(self, vector_weight: float, text_weight: float):
        """Update the weights for combining vector and text search results"""
        # Ensure weights sum to 1.0
        total_weight = vector_weight + text_weight
        if total_weight > 0:
            self.vector_weight = vector_weight / total_weight
            self.text_weight = text_weight / total_weight
        else:
            self.vector_weight = 0.5
            self.text_weight = 0.5
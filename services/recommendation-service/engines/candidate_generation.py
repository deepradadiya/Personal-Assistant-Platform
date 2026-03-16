"""
Candidate Generation Engine - Stage 1 of Two-Stage Recommendation System
Uses embedding similarity and collaborative filtering for candidate generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from sqlalchemy.orm import Session
import logging
import asyncio
import aiohttp
from datetime import datetime, timedelta
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content, User

logger = logging.getLogger(__name__)

class CandidateGenerator:
    """
    Stage 1: Generate candidate items using multiple strategies
    """
    
    def __init__(
        self,
        vector_search_url: str = "http://localhost:8005",
        candidate_pool_size: int = 500,
        min_candidates_per_strategy: int = 50
    ):
        self.vector_search_url = vector_search_url.rstrip('/')
        self.candidate_pool_size = candidate_pool_size
        self.min_candidates_per_strategy = min_candidates_per_strategy
        
        # Strategy weights
        self.strategy_weights = {
            'embedding_similarity': 0.4,
            'collaborative_filtering': 0.3,
            'content_based': 0.2,
            'popularity_based': 0.1
        }
    
    async def generate_candidates(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str] = None,
        db: Session = None
    ) -> List[Dict[str, Any]]:
        """
        Generate candidate items using multiple strategies
        """
        try:
            candidates = []
            
            # Strategy 1: Embedding-based similarity
            embedding_candidates = await self._generate_embedding_candidates(
                user_id, user_interactions, content_type_filter, db
            )
            candidates.extend(self._add_strategy_info(embedding_candidates, 'embedding_similarity'))
            
            # Strategy 2: Collaborative filtering
            cf_candidates = await self._generate_collaborative_candidates(
                user_id, user_interactions, content_type_filter, db
            )
            candidates.extend(self._add_strategy_info(cf_candidates, 'collaborative_filtering'))
            
            # Strategy 3: Content-based filtering
            content_candidates = await self._generate_content_based_candidates(
                user_id, user_interactions, content_type_filter, db
            )
            candidates.extend(self._add_strategy_info(content_candidates, 'content_based'))
            
            # Strategy 4: Popularity-based
            popularity_candidates = await self._generate_popularity_candidates(
                user_id, user_interactions, content_type_filter, db
            )
            candidates.extend(self._add_strategy_info(popularity_candidates, 'popularity_based'))
            
            # Combine and deduplicate candidates
            final_candidates = self._combine_candidates(candidates)
            
            # Limit to candidate pool size
            return final_candidates[:self.candidate_pool_size]
            
        except Exception as e:
            logger.error(f"Error generating candidates for user {user_id}: {str(e)}")
            return []
    
    async def _generate_embedding_candidates(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Generate candidates using embedding similarity"""
        try:
            candidates = []
            
            if not user_interactions:
                return candidates
            
            # Get user's interaction history for embedding-based search
            recent_interactions = sorted(
                user_interactions,
                key=lambda x: x.get('timestamp', 0),
                reverse=True
            )[:10]  # Use recent interactions
            
            # For each recent interaction, find similar content
            for interaction in recent_interactions:
                content_id = interaction.get('content_id')
                if not content_id:
                    continue
                
                # Find similar content using vector search service
                similar_content = await self._find_similar_content_via_api(
                    content_id, content_type_filter
                )
                
                # Weight by interaction type and recency
                interaction_weight = self._get_interaction_weight(interaction.get('interaction_type', 'view'))
                recency_weight = self._get_recency_weight(interaction.get('timestamp'))
                
                for similar_item in similar_content:
                    similar_item['score'] = (
                        similar_item.get('similarity_score', 0.0) * 
                        interaction_weight * 
                        recency_weight
                    )
                    candidates.append(similar_item)
            
            # Also use user's content preferences for embedding search
            user_profile_candidates = await self._generate_profile_based_candidates(
                user_id, user_interactions, content_type_filter
            )
            candidates.extend(user_profile_candidates)
            
            return candidates
            
        except Exception as e:
            logger.error(f"Error generating embedding candidates: {str(e)}")
            return []
    
    async def _generate_collaborative_candidates(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Generate candidates using collaborative filtering"""
        try:
            candidates = []
            
            if not user_interactions or not db:
                return candidates
            
            # Find users with similar interaction patterns
            user_content_ids = set(i.get('content_id') for i in user_interactions if i.get('content_id'))
            
            if not user_content_ids:
                return candidates
            
            # Simple collaborative filtering: find users who interacted with similar content
            similar_users = self._find_similar_users(user_content_ids, db)
            
            # Get content that similar users liked but current user hasn't seen
            for similar_user_id, similarity_score in similar_users[:20]:  # Top 20 similar users
                similar_user_content = self._get_user_preferred_content(
                    similar_user_id, user_content_ids, content_type_filter, db
                )
                
                for content_item in similar_user_content:
                    content_item['score'] = similarity_score * content_item.get('preference_score', 0.5)
                    candidates.append(content_item)
            
            return candidates
            
        except Exception as e:
            logger.error(f"Error generating collaborative candidates: {str(e)}")
            return []
    
    async def _generate_content_based_candidates(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Generate candidates using content-based filtering"""
        try:
            candidates = []
            
            if not user_interactions or not db:
                return candidates
            
            # Analyze user's content preferences
            content_preferences = self._analyze_content_preferences(user_interactions, db)
            
            # Find content matching user preferences
            matching_content = self._find_content_by_preferences(
                content_preferences, content_type_filter, db
            )
            
            for content_item in matching_content:
                # Score based on preference match
                preference_score = self._calculate_preference_match(
                    content_item, content_preferences
                )
                content_item['score'] = preference_score
                candidates.append(content_item)
            
            return candidates
            
        except Exception as e:
            logger.error(f"Error generating content-based candidates: {str(e)}")
            return []
    
    async def _generate_popularity_candidates(
        self,
        user_id: int,
        user_interactions: List[Dict[str, Any]],
        content_type_filter: Optional[str],
        db: Session
    ) -> List[Dict[str, Any]]:
        """Generate candidates using popularity-based filtering"""
        try:
            candidates = []
            
            if not db:
                return candidates
            
            # Get user's interacted content to exclude
            user_content_ids = set(i.get('content_id') for i in user_interactions if i.get('content_id'))
            
            # Get popular content (simplified - in production, use proper popularity metrics)
            popular_content = self._get_popular_content(
                user_content_ids, content_type_filter, db
            )
            
            for content_item in popular_content:
                # Score based on popularity metrics
                popularity_score = self._calculate_popularity_score(content_item)
                content_item['score'] = popularity_score
                candidates.append(content_item)
            
            return candidates
            
        except Exception as e:
            logger.error(f"Error generating popularity candidates: {str(e)}")
            return []
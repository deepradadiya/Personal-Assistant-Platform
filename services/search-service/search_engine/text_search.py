from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_, func
import re
import json
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.models import Content

class TextSearchEngine:
    def __init__(self):
        self.stop_words = {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'will', 'with', 'or', 'but', 'not', 'this', 'they'
        }
    
    def _preprocess_query(self, query: str) -> Dict[str, Any]:
        """Preprocess search query and extract search terms"""
        # Convert to lowercase
        query = query.lower().strip()
        
        # Extract quoted phrases
        quoted_phrases = re.findall(r'"([^"]*)"', query)
        
        # Remove quoted phrases from query for individual word processing
        query_without_quotes = re.sub(r'"[^"]*"', '', query)
        
        # Extract individual words (remove punctuation, split by whitespace)
        words = re.findall(r'\b\w+\b', query_without_quotes)
        
        # Filter out stop words and short words
        keywords = [word for word in words if len(word) > 2 and word not in self.stop_words]
        
        return {
            'original_query': query,
            'keywords': keywords,
            'quoted_phrases': quoted_phrases,
            'has_quotes': len(quoted_phrases) > 0
        }
    
    async def search(self, query: str, content_type: Optional[str] = None, limit: int = 10, db: Session = None) -> List[Dict[str, Any]]:
        """Search content using text-based matching"""
        if not db:
            return []
        
        processed_query = self._preprocess_query(query)
        keywords = processed_query['keywords']
        quoted_phrases = processed_query['quoted_phrases']
        
        if not keywords and not quoted_phrases:
            return []
        
        # Build base query
        base_query = db.query(Content)
        
        # Filter by content type if specified
        if content_type:
            base_query = base_query.filter(Content.content_type == content_type)
        
        # Build search conditions
        search_conditions = []
        
        # Search in title and description
        for keyword in keywords:
            keyword_pattern = f'%{keyword}%'
            keyword_conditions = [
                Content.title.ilike(keyword_pattern),
                Content.description.ilike(keyword_pattern)
            ]
            search_conditions.extend(keyword_conditions)
        
        # Search for quoted phrases (exact matches)
        for phrase in quoted_phrases:
            phrase_pattern = f'%{phrase}%'
            phrase_conditions = [
                Content.title.ilike(phrase_pattern),
                Content.description.ilike(phrase_pattern)
            ]
            search_conditions.extend(phrase_conditions)
        
        if not search_conditions:
            return []
        
        # Execute search with OR conditions
        search_query = base_query.filter(or_(*search_conditions))
        contents = search_query.limit(limit * 2).all()  # Get more for ranking
        
        # Rank results by relevance
        ranked_results = self._rank_results(contents, processed_query)
        
        return ranked_results[:limit]
    
    def _rank_results(self, contents: List, processed_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Rank search results by relevance score"""
        keywords = processed_query['keywords']
        quoted_phrases = processed_query['quoted_phrases']
        
        scored_results = []
        
        for content in contents:
            score = self._calculate_relevance_score(content, keywords, quoted_phrases)
            
            scored_results.append({
                'content_id': content.id,
                'title': content.title,
                'description': content.description,
                'content_type': content.content_type,
                'relevance_score': score,
                'created_at': content.created_at.isoformat() if content.created_at else None,
                'match_details': self._get_match_details(content, keywords, quoted_phrases)
            })
        
        # Sort by relevance score (descending)
        scored_results.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return scored_results
    
    def _calculate_relevance_score(self, content, keywords: List[str], quoted_phrases: List[str]) -> float:
        """Calculate relevance score for a content item"""
        score = 0.0
        
        # Prepare text fields for scoring
        title = (content.title or '').lower()
        description = (content.description or '').lower()
        
        # Score for keywords
        for keyword in keywords:
            # Title matches get higher weight
            title_matches = title.count(keyword)
            description_matches = description.count(keyword)
            
            score += title_matches * 3.0  # Title weight
            score += description_matches * 1.0  # Description weight
            
            # Bonus for exact word matches (not just substrings)
            if f' {keyword} ' in f' {title} ':
                score += 2.0
            if f' {keyword} ' in f' {description} ':
                score += 1.0
        
        # Score for quoted phrases (exact matches get high scores)
        for phrase in quoted_phrases:
            if phrase in title:
                score += 5.0
            if phrase in description:
                score += 3.0
        
        # Bonus for multiple keyword matches (indicates higher relevance)
        matched_keywords = sum(1 for keyword in keywords if keyword in title or keyword in description)
        if matched_keywords > 1:
            score += matched_keywords * 0.5
        
        # Length penalty (prefer more concise, relevant content)
        content_length = len(title) + len(description)
        if content_length > 0:
            score = score / (1 + content_length / 1000.0)  # Normalize by length
        
        return score
    
    def _get_match_details(self, content, keywords: List[str], quoted_phrases: List[str]) -> Dict[str, Any]:
        """Get details about what matched in the content"""
        title = (content.title or '').lower()
        description = (content.description or '').lower()
        
        matched_keywords = []
        matched_phrases = []
        
        for keyword in keywords:
            if keyword in title or keyword in description:
                matched_keywords.append(keyword)
        
        for phrase in quoted_phrases:
            if phrase in title or phrase in description:
                matched_phrases.append(phrase)
        
        return {
            'matched_keywords': matched_keywords,
            'matched_phrases': matched_phrases,
            'title_matches': len([k for k in keywords if k in title]),
            'description_matches': len([k for k in keywords if k in description])
        }
    
    async def search_by_metadata(self, metadata_filters: Dict[str, Any], db: Session, limit: int = 10) -> List[Dict[str, Any]]:
        """Search content by metadata fields"""
        if not db or not metadata_filters:
            return []
        
        # Build query with metadata filters
        query = db.query(Content)
        
        for key, value in metadata_filters.items():
            # Use JSON operators to search in metadata
            if isinstance(value, str):
                # Text search in metadata
                query = query.filter(
                    func.json_extract_path_text(Content.metadata, key).ilike(f'%{value}%')
                )
            else:
                # Exact match for non-string values
                query = query.filter(
                    func.json_extract_path(Content.metadata, key) == str(value)
                )
        
        contents = query.limit(limit).all()
        
        results = []
        for content in contents:
            results.append({
                'content_id': content.id,
                'title': content.title,
                'description': content.description,
                'content_type': content.content_type,
                'metadata': content.metadata,
                'created_at': content.created_at.isoformat() if content.created_at else None
            })
        
        return results
    
    async def get_search_suggestions(self, partial_query: str, db: Session, limit: int = 5) -> List[str]:
        """Get search suggestions based on partial query"""
        if not db or len(partial_query) < 2:
            return []
        
        # Search for titles that start with or contain the partial query
        pattern = f'%{partial_query.lower()}%'
        
        results = db.query(Content.title).filter(
            Content.title.ilike(pattern)
        ).distinct().limit(limit).all()
        
        suggestions = [result[0] for result in results if result[0]]
        
        return suggestions
    
    async def rebuild_index(self, db: Session) -> Dict[str, Any]:
        """Rebuild text search index (for this implementation, just return stats)"""
        # For a simple text search, we don't need to rebuild an index
        # In a production system, you might use Elasticsearch or similar
        
        total_content = db.query(Content).count()
        content_with_title = db.query(Content).filter(Content.title.isnot(None)).count()
        content_with_description = db.query(Content).filter(Content.description.isnot(None)).count()
        
        return {
            "total_content": total_content,
            "content_with_title": content_with_title,
            "content_with_description": content_with_description,
            "searchable_fields": ["title", "description", "metadata"]
        }
    
    async def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the text search capabilities"""
        return {
            "search_type": "SQL-based text search",
            "supported_features": [
                "keyword_search",
                "phrase_search",
                "metadata_search",
                "relevance_ranking"
            ],
            "stop_words_count": len(self.stop_words)
        }
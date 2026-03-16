from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
import torch
from typing import Dict, Any, List, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.database import get_db
from shared.models import Content
from sqlalchemy.orm import Session
import httpx

class QAEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load QA model
        self.qa_pipeline = pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Alternative model for better performance
        self.model_name = "deepset/roberta-base-squad2"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        
        # Search service URL for retrieving relevant content
        self.search_service_url = os.getenv("SEARCH_SERVICE_URL", "http://localhost:8003")
        
        self.max_context_length = 2000
        self.confidence_threshold = 0.3
    
    async def answer_question(self, question: str, context: Optional[str] = None, 
                             content_ids: Optional[List[int]] = None, 
                             user_id: Optional[int] = None) -> Dict[str, Any]:
        """Answer a question using available context or retrieved content"""
        
        # If no context provided, try to retrieve relevant content
        if not context and not content_ids:
            context, sources = await self._retrieve_relevant_context(question, user_id)
        elif content_ids:
            context, sources = await self._get_context_from_content_ids(content_ids)
        else:
            sources = []
        
        if not context:
            return {
                "answer": "I don't have enough information to answer that question.",
                "confidence": 0.0,
                "sources": sources,
                "model_used": "no_context_available"
            }
        
        # Answer the question using the context
        try:
            result = await self._answer_with_context(question, context)
            
            return {
                "answer": result["answer"],
                "confidence": result["confidence"],
                "sources": sources,
                "model_used": result["model_used"]
            }
            
        except Exception as e:
            print(f"QA error: {e}")
            return {
                "answer": "I encountered an error while processing your question.",
                "confidence": 0.0,
                "sources": sources,
                "model_used": "error"
            }
    
    async def _retrieve_relevant_context(self, question: str, user_id: Optional[int]) -> tuple:
        """Retrieve relevant content using the search service"""
        
        try:
            # Call search service
            async with httpx.AsyncClient() as client:
                search_request = {
                    "query": question,
                    "user_id": user_id,
                    "limit": 5
                }
                
                response = await client.post(
                    f"{self.search_service_url}/search",
                    json=search_request,
                    timeout=10.0
                )
                
                if response.status_code == 200:
                    search_results = response.json()
                    return self._extract_context_from_search_results(search_results["results"])
                
        except Exception as e:
            print(f"Error retrieving context: {e}")
        
        return "", []
    
    def _extract_context_from_search_results(self, search_results: List[Dict]) -> tuple:
        """Extract context text and sources from search results"""
        
        context_parts = []
        sources = []
        current_length = 0
        
        for result in search_results:
            # Prepare context text
            text_parts = []
            if result.get("title"):
                text_parts.append(f"Title: {result['title']}")
            if result.get("description"):
                text_parts.append(f"Content: {result['description']}")
            
            context_text = " ".join(text_parts)
            
            # Check if adding this would exceed max length
            if current_length + len(context_text) > self.max_context_length:
                break
            
            context_parts.append(context_text)
            current_length += len(context_text)
            
            # Add to sources
            sources.append({
                "content_id": result["content_id"],
                "title": result.get("title", ""),
                "similarity_score": result.get("similarity_score", 0.0),
                "content_type": result.get("content_type", "")
            })
        
        return " ".join(context_parts), sources
    
    async def _get_context_from_content_ids(self, content_ids: List[int]) -> tuple:
        """Get context from specific content IDs"""
        
        db = next(get_db())
        context_parts = []
        sources = []
        current_length = 0
        
        try:
            for content_id in content_ids:
                content = db.query(Content).filter(Content.id == content_id).first()
                
                if not content:
                    continue
                
                # Prepare context text
                text_parts = []
                if content.title:
                    text_parts.append(f"Title: {content.title}")
                if content.description:
                    text_parts.append(f"Content: {content.description}")
                
                context_text = " ".join(text_parts)
                
                # Check length limit
                if current_length + len(context_text) > self.max_context_length:
                    break
                
                context_parts.append(context_text)
                current_length += len(context_text)
                
                # Add to sources
                sources.append({
                    "content_id": content.id,
                    "title": content.title or "",
                    "content_type": content.content_type,
                    "similarity_score": 1.0  # Direct reference
                })
        
        finally:
            db.close()
        
        return " ".join(context_parts), sources
    
    async def _answer_with_context(self, question: str, context: str) -> Dict[str, Any]:
        """Answer question using provided context"""
        
        # Truncate context if too long
        if len(context) > self.max_context_length:
            context = context[:self.max_context_length]
        
        # Use the QA pipeline
        try:
            result = self.qa_pipeline(question=question, context=context)
            
            answer = result["answer"]
            confidence = result["score"]
            
            # Post-process the answer
            answer = self._post_process_answer(answer, question, context)
            
            # Adjust confidence based on answer quality
            adjusted_confidence = self._adjust_confidence(answer, confidence, question)
            
            return {
                "answer": answer,
                "confidence": adjusted_confidence,
                "model_used": "distilbert-base-cased-distilled-squad"
            }
            
        except Exception as e:
            print(f"QA pipeline error: {e}")
            # Fallback to simple keyword matching
            return await self._fallback_answer(question, context)
    
    def _post_process_answer(self, answer: str, question: str, context: str) -> str:
        """Post-process the generated answer"""
        
        # Clean up the answer
        answer = answer.strip()
        
        # If answer is too short or seems incomplete, try to expand it
        if len(answer) < 10 or not answer.endswith(('.', '!', '?')):
            # Look for more complete sentences in the context
            sentences = context.split('.')
            for sentence in sentences:
                if answer.lower() in sentence.lower():
                    # Found the sentence containing the answer
                    expanded_answer = sentence.strip()
                    if len(expanded_answer) > len(answer) and len(expanded_answer) < 200:
                        answer = expanded_answer
                    break
        
        # Ensure answer ends with proper punctuation
        if answer and not answer.endswith(('.', '!', '?')):
            answer += "."
        
        return answer
    
    def _adjust_confidence(self, answer: str, original_confidence: float, question: str) -> float:
        """Adjust confidence based on answer quality"""
        
        confidence = original_confidence
        
        # Reduce confidence for very short answers
        if len(answer) < 5:
            confidence *= 0.7
        
        # Reduce confidence for generic answers
        generic_phrases = ["i don't know", "not sure", "unclear", "cannot determine"]
        if any(phrase in answer.lower() for phrase in generic_phrases):
            confidence *= 0.5
        
        # Increase confidence for specific, detailed answers
        if len(answer) > 50 and any(char.isdigit() for char in answer):
            confidence *= 1.1
        
        # Ensure confidence is within bounds
        return max(0.0, min(1.0, confidence))
    
    async def _fallback_answer(self, question: str, context: str) -> Dict[str, Any]:
        """Fallback answer generation using simple keyword matching"""
        
        question_words = set(question.lower().split())
        context_sentences = context.split('.')
        
        # Find sentences with most question word overlap
        best_sentence = ""
        best_score = 0
        
        for sentence in context_sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(question_words.intersection(sentence_words))
            
            if overlap > best_score and len(sentence.strip()) > 20:
                best_score = overlap
                best_sentence = sentence.strip()
        
        if best_sentence:
            answer = best_sentence
            confidence = min(0.6, best_score / len(question_words))
        else:
            answer = "I couldn't find a specific answer to your question in the available content."
            confidence = 0.1
        
        return {
            "answer": answer,
            "confidence": confidence,
            "model_used": "keyword_fallback"
        }
    
    async def batch_qa(self, questions: List[str], context: str) -> List[Dict[str, Any]]:
        """Answer multiple questions using the same context"""
        
        results = []
        
        for question in questions:
            try:
                result = await self._answer_with_context(question, context)
                results.append({
                    "question": question,
                    **result
                })
            except Exception as e:
                results.append({
                    "question": question,
                    "answer": f"Error processing question: {str(e)}",
                    "confidence": 0.0,
                    "model_used": "error"
                })
        
        return results
    
    async def get_available_models(self) -> List[str]:
        """Get list of available QA models"""
        return [
            "distilbert-base-cased-distilled-squad",
            "deepset/roberta-base-squad2",
            "keyword_fallback"
        ]
    
    async def validate_question(self, question: str) -> Dict[str, Any]:
        """Validate if a question is answerable"""
        
        # Basic validation
        if not question or len(question.strip()) < 5:
            return {
                "is_valid": False,
                "reason": "Question too short"
            }
        
        # Check if it's actually a question
        question_indicators = ['?', 'what', 'how', 'when', 'where', 'why', 'who', 'which']
        has_question_indicator = any(indicator in question.lower() for indicator in question_indicators)
        
        if not has_question_indicator:
            return {
                "is_valid": False,
                "reason": "Doesn't appear to be a question"
            }
        
        # Check for inappropriate content (basic filter)
        inappropriate_words = ['hack', 'illegal', 'harmful']
        if any(word in question.lower() for word in inappropriate_words):
            return {
                "is_valid": False,
                "reason": "Inappropriate content detected"
            }
        
        return {
            "is_valid": True,
            "question_type": self._classify_question_type(question)
        }
    
    def _classify_question_type(self, question: str) -> str:
        """Classify the type of question"""
        
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['what', 'define', 'explain']):
            return "definition"
        elif any(word in question_lower for word in ['how', 'steps', 'process']):
            return "procedural"
        elif any(word in question_lower for word in ['when', 'date', 'time']):
            return "temporal"
        elif any(word in question_lower for word in ['where', 'location']):
            return "spatial"
        elif any(word in question_lower for word in ['why', 'reason', 'cause']):
            return "causal"
        elif any(word in question_lower for word in ['who', 'person', 'people']):
            return "person"
        else:
            return "general"
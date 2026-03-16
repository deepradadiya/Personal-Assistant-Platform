from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from typing import Dict, Any, List
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from shared.database import get_db
from shared.models import Content
from sqlalchemy.orm import Session

class SummarizationEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load summarization models
        self.bart_summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Alternative model for different styles
        self.t5_model_name = "t5-small"
        self.t5_tokenizer = AutoTokenizer.from_pretrained(self.t5_model_name)
        self.t5_model = AutoModelForSeq2SeqLM.from_pretrained(self.t5_model_name)
        
        # Chunk size for long texts
        self.max_chunk_size = 1024
        self.overlap_size = 100
    
    async def summarize(self, text: str, max_length: int = 150, min_length: int = 30, 
                       style: str = "concise") -> Dict[str, Any]:
        """Summarize text with different styles"""
        
        if not text or len(text.strip()) < 50:
            return {
                "summary": text,
                "model_used": "no_summarization_needed"
            }
        
        try:
            if style == "bullet_points":
                summary = await self._summarize_bullet_points(text, max_length)
                model_used = "t5-small"
            elif style == "detailed":
                summary = await self._summarize_detailed(text, max_length * 2, min_length)
                model_used = "facebook/bart-large-cnn"
            else:  # concise
                summary = await self._summarize_concise(text, max_length, min_length)
                model_used = "facebook/bart-large-cnn"
            
            return {
                "summary": summary,
                "model_used": model_used
            }
            
        except Exception as e:
            print(f"Summarization error: {e}")
            # Fallback to extractive summarization
            return {
                "summary": await self._extractive_summary(text, max_length),
                "model_used": "extractive_fallback"
            }
    
    async def _summarize_concise(self, text: str, max_length: int, min_length: int) -> str:
        """Generate concise summary using BART"""
        
        # Handle long texts by chunking
        if len(text) > self.max_chunk_size:
            chunks = self._chunk_text(text)
            chunk_summaries = []
            
            for chunk in chunks:
                if len(chunk.strip()) > 100:  # Only summarize substantial chunks
                    summary = self.bart_summarizer(
                        chunk,
                        max_length=max_length // len(chunks) + 50,
                        min_length=min_length // len(chunks),
                        do_sample=False
                    )
                    chunk_summaries.append(summary[0]['summary_text'])
            
            # Combine chunk summaries
            combined_text = " ".join(chunk_summaries)
            
            # Final summarization if combined text is still long
            if len(combined_text) > max_length * 2:
                final_summary = self.bart_summarizer(
                    combined_text,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False
                )
                return final_summary[0]['summary_text']
            else:
                return combined_text
        
        else:
            # Direct summarization for shorter texts
            summary = self.bart_summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            return summary[0]['summary_text']
    
    async def _summarize_detailed(self, text: str, max_length: int, min_length: int) -> str:
        """Generate detailed summary with more information preserved"""
        
        # Use longer max_length for detailed summaries
        detailed_max = min(max_length, len(text.split()) // 2)
        
        if len(text) > self.max_chunk_size:
            chunks = self._chunk_text(text)
            detailed_summaries = []
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) > 100:
                    summary = self.bart_summarizer(
                        chunk,
                        max_length=detailed_max // len(chunks) + 100,
                        min_length=min_length,
                        do_sample=False
                    )
                    detailed_summaries.append(f"Section {i+1}: {summary[0]['summary_text']}")
            
            return "\n\n".join(detailed_summaries)
        
        else:
            summary = self.bart_summarizer(
                text,
                max_length=detailed_max,
                min_length=min_length,
                do_sample=False
            )
            return summary[0]['summary_text']
    
    async def _summarize_bullet_points(self, text: str, max_length: int) -> str:
        """Generate bullet point summary using T5"""
        
        # Prepare T5 input
        input_text = f"summarize in bullet points: {text}"
        
        # Tokenize
        inputs = self.t5_tokenizer.encode(
            input_text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )
        
        # Generate
        with torch.no_grad():
            outputs = self.t5_model.generate(
                inputs,
                max_length=max_length,
                min_length=30,
                num_beams=4,
                early_stopping=True
            )
        
        # Decode
        summary = self.t5_tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Format as bullet points if not already formatted
        if "•" not in summary and "-" not in summary:
            sentences = summary.split(". ")
            bullet_points = [f"• {sentence.strip()}" for sentence in sentences if sentence.strip()]
            summary = "\n".join(bullet_points)
        
        return summary
    
    def _chunk_text(self, text: str) -> List[str]:
        """Split long text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.max_chunk_size - self.overlap_size):
            chunk_words = words[i:i + self.max_chunk_size]
            chunks.append(" ".join(chunk_words))
        
        return chunks
    
    async def _extractive_summary(self, text: str, max_length: int) -> str:
        """Simple extractive summarization as fallback"""
        
        sentences = text.split('. ')
        
        # Score sentences by position and length
        scored_sentences = []
        for i, sentence in enumerate(sentences):
            if len(sentence.strip()) > 20:  # Filter very short sentences
                # Simple scoring: prefer sentences from beginning and middle
                position_score = 1.0 if i < len(sentences) * 0.3 else 0.5
                length_score = min(len(sentence.split()) / 20.0, 1.0)
                score = position_score * length_score
                
                scored_sentences.append((score, sentence.strip()))
        
        # Sort by score and select top sentences
        scored_sentences.sort(reverse=True)
        
        summary_sentences = []
        current_length = 0
        
        for score, sentence in scored_sentences:
            if current_length + len(sentence.split()) <= max_length:
                summary_sentences.append(sentence)
                current_length += len(sentence.split())
            else:
                break
        
        return ". ".join(summary_sentences) + "."
    
    async def batch_summarize(self, content_ids: List[int]) -> List[Dict[str, Any]]:
        """Summarize multiple content items in batch"""
        
        results = []
        db = next(get_db())
        
        try:
            for content_id in content_ids:
                content = db.query(Content).filter(Content.id == content_id).first()
                
                if not content:
                    results.append({
                        "content_id": content_id,
                        "error": "Content not found"
                    })
                    continue
                
                # Prepare text for summarization
                text_parts = []
                if content.title:
                    text_parts.append(content.title)
                if content.description:
                    text_parts.append(content.description)
                
                text = ". ".join(text_parts) if text_parts else ""
                
                if not text:
                    results.append({
                        "content_id": content_id,
                        "error": "No text content to summarize"
                    })
                    continue
                
                # Summarize
                try:
                    summary_result = await self.summarize(text, max_length=100, style="concise")
                    
                    results.append({
                        "content_id": content_id,
                        "title": content.title,
                        "original_text": text[:200] + "..." if len(text) > 200 else text,
                        "summary": summary_result["summary"],
                        "model_used": summary_result["model_used"]
                    })
                    
                except Exception as e:
                    results.append({
                        "content_id": content_id,
                        "error": f"Summarization failed: {str(e)}"
                    })
        
        finally:
            db.close()
        
        return results
    
    async def get_available_models(self) -> List[str]:
        """Get list of available summarization models"""
        return [
            "facebook/bart-large-cnn",
            "t5-small",
            "extractive_fallback"
        ]
    
    async def get_summary_statistics(self, text: str, summary: str) -> Dict[str, Any]:
        """Get statistics about the summarization"""
        
        original_words = len(text.split())
        summary_words = len(summary.split())
        
        return {
            "original_word_count": original_words,
            "summary_word_count": summary_words,
            "compression_ratio": summary_words / original_words if original_words > 0 else 0,
            "original_sentences": len(text.split('.')),
            "summary_sentences": len(summary.split('.')),
            "readability_improvement": self._estimate_readability_improvement(text, summary)
        }
    
    def _estimate_readability_improvement(self, original: str, summary: str) -> float:
        """Estimate readability improvement (simple heuristic)"""
        
        # Calculate average sentence length
        orig_sentences = [s.strip() for s in original.split('.') if s.strip()]
        summ_sentences = [s.strip() for s in summary.split('.') if s.strip()]
        
        if not orig_sentences or not summ_sentences:
            return 0.0
        
        orig_avg_length = sum(len(s.split()) for s in orig_sentences) / len(orig_sentences)
        summ_avg_length = sum(len(s.split()) for s in summ_sentences) / len(summ_sentences)
        
        # Shorter sentences are generally more readable
        improvement = max(0, (orig_avg_length - summ_avg_length) / orig_avg_length)
        
        return min(improvement, 1.0)  # Cap at 100% improvement
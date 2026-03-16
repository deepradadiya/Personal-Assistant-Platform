import torch
from transformers import AutoTokenizer, AutoModel, pipeline
from sentence_transformers import SentenceTransformer
import os

class TextProcessor:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Load sentence transformer for embeddings
        self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Load summarization pipeline
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        
        # Load sentiment analysis pipeline
        self.sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
        
    async def process(self, file_path: str, task: str):
        # Read text content
        if file_path:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        else:
            raise ValueError("No text content provided")
        
        if task == "extract_features" or task == "embeddings":
            return await self._extract_embeddings(text)
        elif task == "summarize":
            return await self._summarize_text(text)
        elif task == "sentiment":
            return await self._analyze_sentiment(text)
        elif task == "analyze":
            return await self._analyze_text(text)
        else:
            raise ValueError(f"Unsupported task: {task}")
    
    async def _extract_embeddings(self, text: str):
        # Generate embeddings using sentence transformers
        embeddings = self.sentence_model.encode(text).tolist()
        
        return {
            "output": {
                "embeddings_shape": len(embeddings),
                "text_length": len(text),
                "word_count": len(text.split()),
                "model": "all-MiniLM-L6-v2"
            },
            "embeddings": embeddings
        }
    
    async def _summarize_text(self, text: str):
        # Split text into chunks if too long
        max_chunk_length = 1024
        chunks = [text[i:i+max_chunk_length] for i in range(0, len(text), max_chunk_length)]
        
        summaries = []
        for chunk in chunks:
            if len(chunk.strip()) > 50:  # Only summarize substantial chunks
                try:
                    summary = self.summarizer(chunk, max_length=150, min_length=30, do_sample=False)
                    summaries.append(summary[0]['summary_text'])
                except:
                    summaries.append(chunk[:100] + "...")  # Fallback
        
        final_summary = " ".join(summaries)
        
        return {
            "output": {
                "summary": final_summary,
                "original_length": len(text),
                "summary_length": len(final_summary),
                "compression_ratio": len(final_summary) / len(text) if len(text) > 0 else 0,
                "model": "BART Large CNN"
            }
        }
    
    async def _analyze_sentiment(self, text: str):
        # Analyze sentiment
        sentiment_result = self.sentiment_analyzer(text[:512])  # Limit length for model
        
        return {
            "output": {
                "sentiment": sentiment_result[0]['label'],
                "confidence": sentiment_result[0]['score'],
                "text_length": len(text),
                "model": "RoBERTa Twitter Sentiment"
            }
        }
    
    async def _analyze_text(self, text: str):
        # Comprehensive text analysis
        embeddings_result = await self._extract_embeddings(text)
        sentiment_result = await self._analyze_sentiment(text)
        
        # Basic text statistics
        word_count = len(text.split())
        char_count = len(text)
        sentence_count = len([s for s in text.split('.') if s.strip()])
        
        # Try to generate summary if text is long enough
        summary = ""
        if len(text) > 100:
            try:
                summary_result = await self._summarize_text(text)
                summary = summary_result["output"]["summary"]
            except:
                summary = text[:200] + "..." if len(text) > 200 else text
        
        return {
            "output": {
                "word_count": word_count,
                "character_count": char_count,
                "sentence_count": sentence_count,
                "sentiment": sentiment_result["output"]["sentiment"],
                "sentiment_confidence": sentiment_result["output"]["confidence"],
                "summary": summary,
                "has_embeddings": True,
                "avg_word_length": char_count / word_count if word_count > 0 else 0
            },
            "embeddings": embeddings_result["embeddings"]
        }
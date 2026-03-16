from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from typing import Dict, Any, Optional, List
import uuid
import json
import redis
import os

class ChatEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize Redis for conversation storage
        self.redis_client = redis.Redis(
            host=os.getenv("REDIS_HOST", "localhost"), 
            port=6379, 
            decode_responses=True
        )
        
        # Load chat model (using a smaller model for demo)
        model_name = "microsoft/DialoGPT-medium"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        
        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Alternative: Use text generation pipeline
        self.text_generator = pipeline(
            "text-generation",
            model="gpt2",
            tokenizer="gpt2",
            device=0 if torch.cuda.is_available() else -1
        )
        
        self.max_conversation_length = 10  # Keep last 10 exchanges
        self.max_response_length = 200
    
    async def generate_response(self, message: str, conversation_id: Optional[str] = None, 
                              user_id: Optional[int] = None, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Generate a chat response"""
        
        # Create or get conversation ID
        if not conversation_id:
            conversation_id = str(uuid.uuid4())
        
        # Get conversation history
        conversation_history = await self.get_conversation_history(conversation_id)
        
        # Add context if provided
        context_prompt = ""
        context_used = False
        if context:
            context_used = True
            if "search_results" in context:
                context_prompt = f"Based on the following information: {context['search_results'][:500]}...\n\n"
            elif "content" in context:
                context_prompt = f"Regarding: {context['content'][:300]}...\n\n"
        
        # Prepare input with conversation history
        full_prompt = self._prepare_prompt(message, conversation_history, context_prompt)
        
        # Generate response using GPT-2 (simpler approach)
        try:
            response = await self._generate_with_gpt2(full_prompt)
        except Exception as e:
            print(f"Error with GPT-2: {e}")
            response = await self._generate_fallback_response(message, context)
        
        # Store conversation
        await self._store_conversation_turn(conversation_id, message, response)
        
        return {
            "response": response,
            "conversation_id": conversation_id,
            "model_used": "gpt2",
            "context_used": context_used
        }
    
    def _prepare_prompt(self, message: str, history: List[Dict], context_prompt: str = "") -> str:
        """Prepare the full prompt with history and context"""
        
        # Start with context if available
        prompt_parts = []
        
        if context_prompt:
            prompt_parts.append(context_prompt)
        
        # Add conversation history (last few turns)
        recent_history = history[-6:] if len(history) > 6 else history
        for turn in recent_history:
            prompt_parts.append(f"Human: {turn['message']}")
            prompt_parts.append(f"Assistant: {turn['response']}")
        
        # Add current message
        prompt_parts.append(f"Human: {message}")
        prompt_parts.append("Assistant:")
        
        return "\n".join(prompt_parts)
    
    async def _generate_with_gpt2(self, prompt: str) -> str:
        """Generate response using GPT-2"""
        
        # Truncate prompt if too long
        max_prompt_length = 800
        if len(prompt) > max_prompt_length:
            prompt = prompt[-max_prompt_length:]
        
        # Generate response
        outputs = self.text_generator(
            prompt,
            max_length=len(prompt.split()) + 50,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True,
            pad_token_id=self.text_generator.tokenizer.eos_token_id
        )
        
        # Extract the generated text
        generated_text = outputs[0]['generated_text']
        
        # Extract only the new response (after "Assistant:")
        if "Assistant:" in generated_text:
            response = generated_text.split("Assistant:")[-1].strip()
        else:
            response = generated_text[len(prompt):].strip()
        
        # Clean up the response
        response = self._clean_response(response)
        
        return response
    
    def _clean_response(self, response: str) -> str:
        """Clean and format the generated response"""
        
        # Remove any "Human:" that might have been generated
        if "Human:" in response:
            response = response.split("Human:")[0].strip()
        
        # Remove excessive whitespace
        response = " ".join(response.split())
        
        # Limit length
        if len(response) > self.max_response_length:
            # Try to cut at sentence boundary
            sentences = response.split('. ')
            truncated = ""
            for sentence in sentences:
                if len(truncated + sentence) < self.max_response_length:
                    truncated += sentence + ". "
                else:
                    break
            response = truncated.strip()
        
        # Ensure response is not empty
        if not response or len(response) < 3:
            response = "I understand. Could you tell me more about that?"
        
        return response
    
    async def _generate_fallback_response(self, message: str, context: Optional[Dict] = None) -> str:
        """Generate a fallback response when main model fails"""
        
        # Simple rule-based responses
        message_lower = message.lower()
        
        if any(word in message_lower for word in ['hello', 'hi', 'hey']):
            return "Hello! How can I help you today?"
        
        elif any(word in message_lower for word in ['thank', 'thanks']):
            return "You're welcome! Is there anything else I can help you with?"
        
        elif '?' in message:
            if context and 'search_results' in context:
                return f"Based on the available information, I can help you with that. What specific aspect would you like to know more about?"
            else:
                return "That's an interesting question. Could you provide more details so I can give you a better answer?"
        
        else:
            return "I understand. Could you elaborate on that or let me know how I can assist you?"
    
    async def get_conversation_history(self, conversation_id: str) -> List[Dict[str, str]]:
        """Get conversation history from Redis"""
        try:
            history_json = self.redis_client.get(f"conversation:{conversation_id}")
            if history_json:
                return json.loads(history_json)
            return []
        except Exception as e:
            print(f"Error getting conversation history: {e}")
            return []
    
    async def _store_conversation_turn(self, conversation_id: str, message: str, response: str):
        """Store a conversation turn in Redis"""
        try:
            history = await self.get_conversation_history(conversation_id)
            
            # Add new turn
            history.append({
                "message": message,
                "response": response,
                "timestamp": str(int(time.time()))
            })
            
            # Keep only recent history
            if len(history) > self.max_conversation_length:
                history = history[-self.max_conversation_length:]
            
            # Store back to Redis with expiration (24 hours)
            self.redis_client.setex(
                f"conversation:{conversation_id}",
                86400,  # 24 hours
                json.dumps(history)
            )
            
        except Exception as e:
            print(f"Error storing conversation: {e}")
    
    async def clear_conversation(self, conversation_id: str):
        """Clear conversation history"""
        try:
            self.redis_client.delete(f"conversation:{conversation_id}")
        except Exception as e:
            print(f"Error clearing conversation: {e}")
    
    async def get_available_models(self) -> List[str]:
        """Get list of available chat models"""
        return [
            "gpt2",
            "microsoft/DialoGPT-medium",
            "facebook/blenderbot-400M-distill"
        ]

# Import time for timestamp
import time
"""
Middleware for API Gateway with Event Streaming
"""

import time
import uuid
import logging
import json
import asyncio
from typing import Callable
from datetime import datetime
from fastapi import Request, Response, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from starlette.middleware.base import BaseHTTPMiddleware
import jwt
from .config import config

# Import event producer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'streaming'))
try:
    from kafka_producer import get_event_producer
except ImportError:
    # Fallback if streaming is not available
    def get_event_producer():
        return None

logger = logging.getLogger(__name__)

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for logging requests and responses with event streaming"""
    
    def __init__(self, app):
        super().__init__(app)
        self.event_producer = None
        self._initialize_producer()
    
    def _initialize_producer(self):
        """Initialize Kafka producer"""
        try:
            self.event_producer = get_event_producer()
            if self.event_producer:
                logger.info("Event streaming enabled in request logging middleware")
        except Exception as e:
            logger.warning(f"Event streaming not available: {str(e)}")
            self.event_producer = None
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Generate request ID
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        
        # Extract user information
        user_id = self._extract_user_id(request)
        session_id = self._extract_session_id(request)
        
        # Log request
        start_time = time.time()
        logger.info(
            f"Request started - ID: {request_id}, Method: {request.method}, "
            f"URL: {request.url}, Client: {request.client.host if request.client else 'unknown'}, "
            f"User: {user_id}"
        )
        
        # Process request
        response = await call_next(request)
        
        # Log response
        process_time = time.time() - start_time
        logger.info(
            f"Request completed - ID: {request_id}, Status: {response.status_code}, "
            f"Time: {process_time:.3f}s"
        )
        
        # Stream user activity event asynchronously
        if self.event_producer and user_id:
            asyncio.create_task(self._stream_activity_event(
                request, response, user_id, session_id, request_id, process_time
            ))
        
        # Add headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = str(process_time)
        
        return response
    
    def _extract_user_id(self, request: Request) -> str:
        """Extract user ID from request"""
        # Try different sources for user ID
        user_id = request.headers.get("X-User-ID")
        if not user_id:
            user_id = request.query_params.get("user_id")
        if not user_id and hasattr(request, 'path_params'):
            user_id = request.path_params.get("user_id")
        return user_id
    
    def _extract_session_id(self, request: Request) -> str:
        """Extract session ID from request"""
        session_id = request.headers.get("X-Session-ID")
        if not session_id:
            session_id = request.query_params.get("session_id")
        return session_id
    
    async def _stream_activity_event(self, request: Request, response: Response,
                                   user_id: str, session_id: str, request_id: str,
                                   process_time: float):
        """Stream user activity event to Kafka"""
        try:
            # Determine activity type based on request
            activity_type = self._determine_activity_type(request)
            
            # Prepare event details
            details = {
                'request_id': request_id,
                'method': request.method,
                'path': str(request.url.path),
                'query_params': dict(request.query_params),
                'user_agent': request.headers.get('user-agent'),
                'referer': request.headers.get('referer'),
                'status_code': response.status_code,
                'process_time_seconds': process_time,
                'content_length': response.headers.get('content-length'),
                'ip_address': request.client.host if request.client else None
            }
            
            # Stream the event
            success = self.event_producer.publish_user_activity(
                user_id=user_id,
                activity_type=activity_type,
                details=details,
                session_id=session_id
            )
            
            if not success:
                logger.warning(f"Failed to stream activity event for user {user_id}")
                
        except Exception as e:
            logger.error(f"Error streaming activity event: {str(e)}")
    
    def _determine_activity_type(self, request: Request) -> str:
        """Determine activity type based on request path and method"""
        path = request.url.path.lower()
        method = request.method.upper()
        
        # Map paths to activity types
        if '/search' in path:
            return 'search_request'
        elif '/recommend' in path:
            return 'recommendation_request'
        elif '/upload' in path:
            return 'content_upload_request'
        elif '/chat' in path:
            return 'chat_interaction'
        elif '/multimodal' in path:
            return 'multimodal_request'
        elif method == 'GET' and any(x in path for x in ['/content', '/item', '/page']):
            return 'content_view'
        elif method == 'POST':
            return 'api_interaction'
        elif method == 'GET':
            return 'page_view'
        else:
            return 'api_request'

class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple rate limiting middleware"""
    
    def __init__(self, app, requests_per_minute: int = 100):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.requests = {}  # In production, use Redis
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        current_time = time.time()
        
        # Clean old entries
        cutoff_time = current_time - 60  # 1 minute ago
        self.requests = {
            ip: timestamps for ip, timestamps in self.requests.items()
            if any(t > cutoff_time for t in timestamps)
        }
        
        # Check rate limit
        if client_ip in self.requests:
            self.requests[client_ip] = [
                t for t in self.requests[client_ip] if t > cutoff_time
            ]
            
            if len(self.requests[client_ip]) >= self.requests_per_minute:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please try again later."
                )
        else:
            self.requests[client_ip] = []
        
        # Add current request
        self.requests[client_ip].append(current_time)
        
        return await call_next(request)

class AuthenticationMiddleware:
    """JWT Authentication middleware"""
    
    def __init__(self):
        self.security = HTTPBearer(auto_error=False)
    
    async def verify_token(self, credentials: HTTPAuthorizationCredentials = None) -> dict:
        """Verify JWT token"""
        if not credentials:
            return {"authenticated": False, "user_id": None}
        
        try:
            payload = jwt.decode(
                credentials.credentials,
                config.JWT_SECRET_KEY,
                algorithms=[config.JWT_ALGORITHM]
            )
            
            return {
                "authenticated": True,
                "user_id": payload.get("user_id"),
                "username": payload.get("username"),
                "exp": payload.get("exp")
            }
            
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token has expired")
        except jwt.JWTError:
            raise HTTPException(status_code=401, detail="Invalid token")

class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    """Global error handling middleware"""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        try:
            return await call_next(request)
        except HTTPException:
            # Re-raise HTTP exceptions
            raise
        except Exception as e:
            # Log unexpected errors
            request_id = getattr(request.state, 'request_id', 'unknown')
            logger.error(f"Unexpected error in request {request_id}: {str(e)}", exc_info=True)
            
            # Return generic error response
            raise HTTPException(
                status_code=500,
                detail="Internal server error. Please try again later."
            )

# Authentication instance
auth = AuthenticationMiddleware()

class RecommendationClickMiddleware(BaseHTTPMiddleware):
    """Middleware to capture recommendation click events"""
    
    def __init__(self, app):
        super().__init__(app)
        self.event_producer = None
        self._initialize_producer()
    
    def _initialize_producer(self):
        """Initialize Kafka producer"""
        try:
            self.event_producer = get_event_producer()
            if self.event_producer:
                logger.info("Recommendation click middleware initialized")
        except Exception as e:
            logger.warning(f"Event streaming not available for recommendation clicks: {str(e)}")
            self.event_producer = None
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Store original body for processing
        body = None
        if (request.method == "POST" and 
            "/recommendation/click" in request.url.path and 
            self.event_producer):
            
            try:
                body = await request.body()
                # Create a new request with the same body
                async def receive():
                    return {"type": "http.request", "body": body}
                
                request._receive = receive
            except Exception as e:
                logger.error(f"Error reading request body: {str(e)}")
        
        response = await call_next(request)
        
        # Process recommendation click if applicable
        if body and self.event_producer:
            asyncio.create_task(self._process_recommendation_click(body, request))
        
        return response
    
    async def _process_recommendation_click(self, body: bytes, request: Request):
        """Process recommendation click event"""
        try:
            data = json.loads(body.decode('utf-8'))
            
            user_id = data.get('user_id') or self._extract_user_id(request)
            recommendation_id = data.get('recommendation_id')
            item_id = data.get('item_id')
            position = data.get('position')
            session_id = data.get('session_id') or request.headers.get("X-Session-ID")
            
            context = {
                'page_url': data.get('page_url'),
                'recommendation_type': data.get('recommendation_type'),
                'algorithm': data.get('algorithm'),
                'timestamp': datetime.utcnow().isoformat(),
                'user_agent': request.headers.get('user-agent'),
                'referer': request.headers.get('referer')
            }
            
            success = self.event_producer.publish_recommendation_click(
                user_id=user_id,
                recommendation_id=recommendation_id,
                item_id=item_id,
                position=position,
                context=context,
                session_id=session_id
            )
            
            if not success:
                logger.warning(f"Failed to stream recommendation click event")
                
        except Exception as e:
            logger.error(f"Error processing recommendation click: {str(e)}")
    
    def _extract_user_id(self, request: Request) -> str:
        """Extract user ID from request"""
        return request.headers.get("X-User-ID") or request.query_params.get("user_id")

class ContentUploadMiddleware(BaseHTTPMiddleware):
    """Middleware to capture content upload events"""
    
    def __init__(self, app):
        super().__init__(app)
        self.event_producer = None
        self._initialize_producer()
    
    def _initialize_producer(self):
        """Initialize Kafka producer"""
        try:
            self.event_producer = get_event_producer()
            if self.event_producer:
                logger.info("Content upload middleware initialized")
        except Exception as e:
            logger.warning(f"Event streaming not available for content uploads: {str(e)}")
            self.event_producer = None
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Check if this is a content upload request
        is_upload = (request.method == "POST" and 
                    any(path in request.url.path for path in ['/upload', '/multimodal']))
        
        response = await call_next(request)
        
        # Process content upload if applicable
        if is_upload and self.event_producer and response.status_code < 400:
            asyncio.create_task(self._process_content_upload(request, response))
        
        return response
    
    async def _process_content_upload(self, request: Request, response: Response):
        """Process content upload event"""
        try:
            user_id = self._extract_user_id(request)
            session_id = request.headers.get("X-Session-ID")
            
            # Extract content information from response headers or generate
            content_id = response.headers.get("X-Content-ID") or str(uuid.uuid4())
            content_type = self._determine_content_type(request)
            
            content_metadata = {
                'upload_path': str(request.url.path),
                'content_length': request.headers.get('content-length'),
                'content_type_header': request.headers.get('content-type'),
                'user_agent': request.headers.get('user-agent'),
                'timestamp': datetime.utcnow().isoformat()
            }
            
            success = self.event_producer.publish_content_upload(
                user_id=user_id,
                content_id=content_id,
                content_type=content_type,
                content_metadata=content_metadata,
                session_id=session_id
            )
            
            if not success:
                logger.warning(f"Failed to stream content upload event")
                
        except Exception as e:
            logger.error(f"Error processing content upload: {str(e)}")
    
    def _extract_user_id(self, request: Request) -> str:
        """Extract user ID from request"""
        return request.headers.get("X-User-ID") or request.query_params.get("user_id")
    
    def _determine_content_type(self, request: Request) -> str:
        """Determine content type from request"""
        path = request.url.path.lower()
        content_type_header = request.headers.get('content-type', '').lower()
        
        if 'image' in content_type_header:
            return 'image'
        elif 'video' in content_type_header:
            return 'video'
        elif 'audio' in content_type_header:
            return 'audio'
        elif 'text' in content_type_header or 'json' in content_type_header:
            return 'text'
        elif '/multimodal' in path:
            return 'multimodal'
        else:
            return 'unknown'
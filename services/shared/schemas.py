from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

# User Schemas
class UserBase(BaseModel):
    email: str
    username: str

class UserCreate(UserBase):
    pass

class User(UserBase):
    id: int
    created_at: datetime
    
    class Config:
        from_attributes = True

# Content Schemas
class ContentBase(BaseModel):
    content_type: str
    title: str
    description: Optional[str] = None

class ContentCreate(ContentBase):
    pass

class Content(ContentBase):
    id: int
    user_id: int
    file_path: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: datetime
    
    class Config:
        from_attributes = True

# Multimodal Processing Schemas
class MultimodalRequest(BaseModel):
    content_id: Optional[int] = None
    file_path: Optional[str] = None
    content_type: str
    task: str  # transcribe, summarize, extract_features, etc.

class MultimodalResponse(BaseModel):
    content_id: Optional[int] = None
    task: str
    result: Dict[str, Any]
    embeddings: Optional[List[float]] = None
    processing_time: float

# Recommendation Schemas
class RecommendationRequest(BaseModel):
    user_id: int
    content_type: Optional[str] = None
    limit: int = 10

class RecommendationResponse(BaseModel):
    user_id: int
    recommendations: List[Dict[str, Any]]
    model_version: str
    timestamp: datetime

# Search Schemas
class SearchRequest(BaseModel):
    query: str
    content_type: Optional[str] = None
    user_id: Optional[int] = None
    limit: int = 10

class SearchResponse(BaseModel):
    query: str
    results: List[Dict[str, Any]]
    total_results: int
    search_time: float

# Training Schemas
class TrainingJobCreate(BaseModel):
    job_name: str
    model_type: str
    config: Dict[str, Any]

class TrainingJob(BaseModel):
    id: int
    job_name: str
    model_type: str
    status: str
    config: Dict[str, Any]
    metrics: Optional[Dict[str, Any]] = None
    created_at: datetime
    
    class Config:
        from_attributes = True
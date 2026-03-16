from sqlalchemy import Column, Integer, String, Text, DateTime, Float, JSON, Boolean, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from .database import Base

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    username = Column(String, unique=True, index=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    interactions = relationship("UserInteraction", back_populates="user")
    content_uploads = relationship("Content", back_populates="user")

class Content(Base):
    __tablename__ = "content"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    content_type = Column(String)  # text, image, audio, video
    title = Column(String)
    description = Column(Text)
    file_path = Column(String)
    content_metadata = Column(JSON)  # Renamed from metadata to avoid SQLAlchemy conflict
    embeddings = Column(JSON)  # Store as JSON for now, could use vector extension
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="content_uploads")
    interactions = relationship("UserInteraction", back_populates="content")

class UserInteraction(Base):
    __tablename__ = "user_interactions"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    content_id = Column(Integer, ForeignKey("content.id"))
    interaction_type = Column(String)  # view, like, share, download
    rating = Column(Float, nullable=True)
    duration = Column(Float, nullable=True)  # time spent
    timestamp = Column(DateTime(timezone=True), server_default=func.now())
    
    # Relationships
    user = relationship("User", back_populates="interactions")
    content = relationship("Content", back_populates="interactions")

class ModelVersion(Base):
    __tablename__ = "model_versions"
    
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String, index=True)
    version = Column(String)
    model_type = Column(String)  # recommendation, multimodal, etc.
    metrics = Column(JSON)
    parameters = Column(JSON)
    model_path = Column(String)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

class TrainingJob(Base):
    __tablename__ = "training_jobs"
    
    id = Column(Integer, primary_key=True, index=True)
    job_name = Column(String)
    model_type = Column(String)
    status = Column(String)  # pending, running, completed, failed
    config = Column(JSON)
    metrics = Column(JSON)
    logs = Column(Text)
    started_at = Column(DateTime(timezone=True))
    completed_at = Column(DateTime(timezone=True))
    created_at = Column(DateTime(timezone=True), server_default=func.now())
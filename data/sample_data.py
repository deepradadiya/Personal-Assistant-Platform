import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from shared.database import Base
from shared.models import User, Content, UserInteraction
import json
from datetime import datetime, timedelta
import random

def create_sample_data(database_url: str):
    """Create sample data for the AI platform"""
    
    engine = create_engine(database_url)
    Base.metadata.create_all(bind=engine)
    
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    
    try:
        # Create sample users
        users = [
            User(email="alice@example.com", username="alice"),
            User(email="bob@example.com", username="bob"),
            User(email="charlie@example.com", username="charlie"),
            User(email="diana@example.com", username="diana"),
            User(email="eve@example.com", username="eve")
        ]
        
        for user in users:
            db.add(user)
        db.commit()
        
        # Create sample content
        sample_contents = [
            {
                "title": "Machine Learning Fundamentals",
                "description": "An introduction to machine learning concepts and algorithms",
                "content_type": "text",
                "metadata": {"category": "education", "difficulty": "beginner"}
            },
            {
                "title": "Beautiful Sunset",
                "description": "A stunning sunset over the mountains",
                "content_type": "image",
                "metadata": {"location": "mountains", "time": "evening"}
            },
            {
                "title": "Classical Music Piece",
                "description": "A beautiful classical composition",
                "content_type": "audio",
                "metadata": {"genre": "classical", "duration": 180}
            },
            {
                "title": "Cooking Tutorial",
                "description": "How to make pasta from scratch",
                "content_type": "video",
                "metadata": {"category": "cooking", "duration": 600}
            },
            {
                "title": "Python Programming Guide",
                "description": "Complete guide to Python programming for beginners",
                "content_type": "text",
                "metadata": {"category": "programming", "language": "python"}
            },
            {
                "title": "Nature Photography",
                "description": "Collection of nature photographs",
                "content_type": "image",
                "metadata": {"category": "photography", "theme": "nature"}
            },
            {
                "title": "Podcast Episode 1",
                "description": "Discussion about artificial intelligence",
                "content_type": "audio",
                "metadata": {"series": "AI Talks", "episode": 1}
            },
            {
                "title": "Data Science Workflow",
                "description": "End-to-end data science project workflow",
                "content_type": "text",
                "metadata": {"category": "data-science", "difficulty": "intermediate"}
            }
        ]
        
        contents = []
        for i, content_data in enumerate(sample_contents):
            content = Content(
                user_id=random.randint(1, 5),
                title=content_data["title"],
                description=content_data["description"],
                content_type=content_data["content_type"],
                metadata=json.dumps(content_data["metadata"]),
                file_path=f"/data/sample_{i+1}.{content_data['content_type']}"
            )
            contents.append(content)
            db.add(content)
        
        db.commit()
        
        # Create sample interactions
        interaction_types = ["view", "like", "share", "download"]
        
        for user_id in range(1, 6):
            # Each user interacts with random content
            content_ids = random.sample(range(1, len(contents) + 1), random.randint(3, 6))
            
            for content_id in content_ids:
                for _ in range(random.randint(1, 3)):  # Multiple interactions per content
                    interaction = UserInteraction(
                        user_id=user_id,
                        content_id=content_id,
                        interaction_type=random.choice(interaction_types),
                        rating=random.uniform(3.0, 5.0) if random.random() > 0.3 else None,
                        duration=random.uniform(10, 300) if random.random() > 0.5 else None,
                        timestamp=datetime.now() - timedelta(days=random.randint(0, 30))
                    )
                    db.add(interaction)
        
        db.commit()
        
        print(f"Created {len(users)} users")
        print(f"Created {len(contents)} content items")
        print(f"Created sample interactions")
        
    except Exception as e:
        print(f"Error creating sample data: {e}")
        db.rollback()
    finally:
        db.close()

if __name__ == "__main__":
    database_url = "postgresql://admin:password@localhost:5432/ai_platform"
    create_sample_data(database_url)
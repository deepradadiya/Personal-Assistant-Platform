"""
Authentication routes for API Gateway
"""

from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
import jwt
import bcrypt
from datetime import datetime, timedelta
from ..config import config
from ..middleware import auth

router = APIRouter(prefix="/auth", tags=["authentication"])

class LoginRequest(BaseModel):
    username: str
    password: str

class LoginResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in: int
    user_id: int
    username: str

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str

class TokenResponse(BaseModel):
    valid: bool
    user_id: int = None
    username: str = None
    expires_at: datetime = None

@router.post("/login", response_model=LoginResponse)
async def login(request: LoginRequest):
    """Authenticate user and return JWT token"""
    
    # In production, verify against database
    # This is a mock implementation
    if request.username == "demo" and request.password == "password":
        user_id = 1
        username = request.username
        
        # Create JWT token
        expiration = datetime.utcnow() + timedelta(hours=config.JWT_EXPIRATION_HOURS)
        payload = {
            "user_id": user_id,
            "username": username,
            "exp": expiration
        }
        
        token = jwt.encode(payload, config.JWT_SECRET_KEY, algorithm=config.JWT_ALGORITHM)
        
        return LoginResponse(
            access_token=token,
            token_type="bearer",
            expires_in=config.JWT_EXPIRATION_HOURS * 3600,
            user_id=user_id,
            username=username
        )
    else:
        raise HTTPException(status_code=401, detail="Invalid credentials")

@router.post("/register")
async def register(request: RegisterRequest):
    """Register new user"""
    
    # In production, save to database
    # This is a mock implementation
    
    # Hash password
    hashed_password = bcrypt.hashpw(request.password.encode('utf-8'), bcrypt.gensalt())
    
    return {
        "message": "User registered successfully",
        "username": request.username,
        "email": request.email
    }

@router.get("/verify", response_model=TokenResponse)
async def verify_token(token_data: dict = Depends(auth.verify_token)):
    """Verify JWT token"""
    
    if token_data["authenticated"]:
        return TokenResponse(
            valid=True,
            user_id=token_data["user_id"],
            username=token_data["username"],
            expires_at=datetime.fromtimestamp(token_data["exp"])
        )
    else:
        return TokenResponse(valid=False)

@router.post("/refresh")
async def refresh_token(token_data: dict = Depends(auth.verify_token)):
    """Refresh JWT token"""
    
    if not token_data["authenticated"]:
        raise HTTPException(status_code=401, detail="Invalid token")
    
    # Create new token
    expiration = datetime.utcnow() + timedelta(hours=config.JWT_EXPIRATION_HOURS)
    payload = {
        "user_id": token_data["user_id"],
        "username": token_data["username"],
        "exp": expiration
    }
    
    new_token = jwt.encode(payload, config.JWT_SECRET_KEY, algorithm=config.JWT_ALGORITHM)
    
    return {
        "access_token": new_token,
        "token_type": "bearer",
        "expires_in": config.JWT_EXPIRATION_HOURS * 3600
    }
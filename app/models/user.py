"""
User and session data models for the Movie Recommendation Chatbot.
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from bson import ObjectId


class PyObjectId(ObjectId):
    """Custom ObjectId for MongoDB compatibility."""
    
    @classmethod
    def __get_pydantic_core_schema__(cls, source_type, handler):
        """Get Pydantic core schema for ObjectId."""
        from pydantic_core import core_schema
        
        def validate_object_id(v, info):
            if isinstance(v, str):
                if not ObjectId.is_valid(v):
                    raise ValueError("Invalid ObjectId")
                return str(ObjectId(v))
            elif isinstance(v, ObjectId):
                return str(v)
            else:
                raise ValueError("Invalid ObjectId")
        
        return core_schema.with_info_plain_validator_function(
            validate_object_id
        )


class User(BaseModel):
    """User model for persistent user data."""
    
    id: Optional[PyObjectId] = Field(default_factory=PyObjectId, alias="_id")
    user_id: str = Field(..., description="Unique user identifier")
    username: Optional[str] = Field(None, description="Username")
    email: Optional[str] = Field(None, description="User email")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="User creation time")
    last_updated: datetime = Field(default_factory=datetime.utcnow, description="Last update time")
    favorites: List["Movie"] = Field(default_factory=list, description="User's favorite movies (persistent across sessions)")
    feedback: List["Feedback"] = Field(default_factory=list, description="User feedback history (persistent across sessions)")
    total_sessions: int = Field(0, description="Total number of sessions")
    last_session_at: Optional[datetime] = Field(None, description="Last session time")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "user_id": "user_123",
                "username": "john_doe",
                "email": "john@example.com",
                "favorites": [
                    {"id": 550, "title": "Fight Club"},
                    {"id": 13, "title": "Forrest Gump"}
                ],
                "feedback": [
                    {"movie_id": 550, "rating": 5, "feedback_type": "like"}
                ],
                "total_sessions": 5,
                "last_session_at": "2024-01-15T10:30:00Z"
            }
        }
    }


class UserPreferences(BaseModel):
    """User movie preferences model."""
    
    genres: List[str] = Field(default_factory=list, description="Preferred movie genres")
    actors: List[str] = Field(default_factory=list, description="Favorite actors")
    directors: List[str] = Field(default_factory=list, description="Favorite directors")
    min_rating: float = Field(0.0, ge=0.0, le=10.0, description="Minimum rating preference")
    max_rating: float = Field(10.0, ge=0.0, le=10.0, description="Maximum rating preference")
    year_range: Optional[tuple[int, int]] = Field(None, description="Preferred year range")
    mood: Optional[str] = Field(None, description="Current mood preference")
    language: str = Field("en", description="Preferred language")
    exclude_watched: bool = Field(False, description="Exclude already watched movies")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "genres": ["action", "thriller"],
                "actors": ["Tom Cruise", "Denzel Washington"],
                "directors": ["Christopher Nolan"],
                "min_rating": 7.0,
                "max_rating": 10.0,
                "year_range": [2010, 2023],
                "mood": "excited",
                "language": "en",
                "exclude_watched": True
            }
        }
    }


class Message(BaseModel):
    """Chat message model."""
    
    id: Optional[str] = Field(None, description="Message ID")
    session_id: str = Field(..., description="Session ID")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Message timestamp")
    sender: str = Field(..., description="Message sender (user/bot)")
    content: str = Field(..., description="Message content")
    intent: Optional[str] = Field(None, description="Extracted intent")
    entities: Dict[str, Any] = Field(default_factory=dict, description="Extracted entities")
    confidence: float = Field(1.0, ge=0.0, le=1.0, description="Intent confidence")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "sender": "user",
                "content": "I want to watch an action movie",
                "intent": "movie_request",
                "entities": {"genre": "action"},
                "confidence": 0.95
            }
        }
    }


class Movie(BaseModel):
    """Movie data model."""
    
    id: int = Field(..., description="TMDb movie ID")
    title: str = Field(..., description="Movie title")
    overview: str = Field("", description="Movie overview")
    release_date: str = Field("", description="Release date")
    rating: float = Field(0.0, ge=0.0, le=10.0, description="Average rating")
    vote_count: int = Field(0, description="Number of votes")
    genres: List[str] = Field(default_factory=list, description="Movie genres")
    actors: List[str] = Field(default_factory=list, description="Main actors")
    director: str = Field("", description="Movie director")
    poster_url: str = Field("", description="Poster image URL")
    backdrop_url: str = Field("", description="Backdrop image URL")
    runtime: int = Field(0, description="Movie runtime in minutes")
    language: str = Field("en", description="Original language")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "id": 12345,
                "title": "Mission: Impossible - Dead Reckoning Part One",
                "overview": "Ethan Hunt and his IMF team must track down a terrifying new weapon...",
                "release_date": "2023-07-12",
                "rating": 7.8,
                "vote_count": 1234,
                "genres": ["Action", "Adventure", "Thriller"],
                "actors": ["Tom Cruise", "Hayley Atwell"],
                "director": "Christopher McQuarrie",
                "poster_url": "https://image.tmdb.org/t/p/w500/...",
                "backdrop_url": "https://image.tmdb.org/t/p/original/...",
                "runtime": 163,
                "language": "en"
            }
        }
    }


class Feedback(BaseModel):
    """User feedback model."""
    
    id: Optional[str] = Field(None, description="Feedback ID")
    session_id: str = Field(..., description="Session ID")
    movie_id: int = Field(..., description="TMDb movie ID")
    rating: int = Field(..., ge=1, le=5, description="User rating (1-5)")
    feedback_type: str = Field(..., description="Feedback type (like/dislike/neutral)")
    comment: Optional[str] = Field(None, description="Optional comment")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Feedback timestamp")
    
    # Movie details for similarity calculation
    movie_title: Optional[str] = Field(None, description="Movie title")
    movie_genres: List[str] = Field(default_factory=list, description="Movie genres")
    movie_actors: List[str] = Field(default_factory=list, description="Movie actors")
    movie_director: Optional[str] = Field(None, description="Movie director")
    movie_rating: Optional[float] = Field(None, description="Movie rating")
    movie_year: Optional[int] = Field(None, description="Movie release year")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "movie_id": 12345,
                "rating": 4,
                "feedback_type": "like",
                "comment": "Great action movie!",
                "movie_title": "The Matrix",
                "movie_genres": ["Action", "Sci-Fi"],
                "movie_actors": ["Keanu Reeves", "Laurence Fishburne"],
                "movie_director": "Lana Wachowski",
                "movie_rating": 8.7,
                "movie_year": 1999
            }
        }
    }


class UserSession(BaseModel):
    """User session model for MongoDB."""
    
    id: Optional[PyObjectId] = Field(default_factory=PyObjectId, alias="_id")
    session_id: str = Field(..., description="Unique session identifier")
    user_id: str = Field(..., description="User identifier")
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Session creation time")
    last_updated: datetime = Field(default_factory=datetime.utcnow, description="Last update time")
    preferences: UserPreferences = Field(default_factory=UserPreferences, description="Session-specific preferences")
    conversation_history: List[Message] = Field(default_factory=list, description="Session-specific chat history")
    recommendation_history: List[Movie] = Field(default_factory=list, description="Session-specific recommended movies")
    pending_feedback: Optional[Dict[str, Any]] = Field(None, description="Pending feedback data for clarification")
    
    model_config = {
        "json_encoders": {ObjectId: str},
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "user_id": "user_456",
                "preferences": {
                    "genres": ["action", "thriller"],
                    "actors": ["Tom Cruise"],
                    "min_rating": 7.0,
                    "max_rating": 10.0
                },
                "conversation_history": [],
                "recommendation_history": [],
                "pending_feedback": None
            }
        }
    }


class ChatRequest(BaseModel):
    """Chat request model."""
    
    session_id: Optional[str] = Field(None, description="Session ID (optional for new sessions)")
    user_id: str = Field(..., description="User ID (required)")
    message: str = Field(..., description="User message")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "user_id": "john_doe",
                "message": "I want to watch an action movie"
            }
        }
    }


class ChatResponse(BaseModel):
    """Chat response model."""
    
    session_id: str = Field(..., description="Session ID")
    message: str = Field(..., description="Bot response")
    recommendations: Optional[List[Movie]] = Field(None, description="Movie recommendations")
    intent: Optional[str] = Field(None, description="Detected intent")
    confidence: float = Field(1.0, description="Intent confidence")
    requires_clarification: bool = Field(False, description="Whether clarification is needed")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "message": "I found some great action movies for you!",
                "recommendations": [],
                "intent": "movie_recommendation",
                "confidence": 0.95,
                "requires_clarification": False
            }
        }
    }


class FavoriteRequest(BaseModel):
    """Favorite movie request model."""
    
    session_id: str = Field(..., description="Session ID")
    movie_id: int = Field(..., description="TMDb movie ID")
    action: str = Field(..., description="Action (add/remove)")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "session_id": "session_123",
                "movie_id": 12345,
                "action": "add"
            }
        }
    }

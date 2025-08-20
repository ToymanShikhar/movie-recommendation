"""
Configuration management for the Movie Recommendation Chatbot.
"""
from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # LLM Configuration
    gemini_api_key: Optional[str] = Field(None, env="GEMINI_API_KEY")
    
    # TMDb API Configuration
    tmdb_api_key: Optional[str] = Field(None, env="TMDB_API_KEY")
    tmdb_read_access_token: Optional[str] = Field(None, env="TMDB_READ_ACCESS_TOKEN")
    
    # Database Configuration
    mongodb_uri: str = Field("mongodb://localhost:27017/movie_chatbot", env="MONGODB_URI")
    
    # LangSmith Configuration (Optional)
    langsmith_api_key: Optional[str] = Field(None, env="LANGSMITH_API_KEY")
    
    # Application Configuration
    app_name: str = Field("Movie Recommendation Chatbot", env="APP_NAME")
    app_version: str = Field("1.0.0", env="APP_VERSION")
    debug: bool = Field(True, env="DEBUG")
    log_level: str = Field("INFO", env="LOG_LEVEL")
    
    # Feature Flags
    enable_langsmith: bool = Field(True, env="ENABLE_LANGSMITH")
    enable_feedback_loop: bool = Field(True, env="ENABLE_FEEDBACK_LOOP")
    enable_caching: bool = Field(True, env="ENABLE_CACHING")
    
    # API Configuration
    api_host: str = Field("0.0.0.0", env="API_HOST")
    api_port: int = Field(8000, env="API_PORT")
    cors_origins: List[str] = Field(
        ["http://localhost:3000", "http://localhost:8000"], 
        env="CORS_ORIGINS"
    )
    
    # Session Configuration
    session_timeout: int = Field(3600, env="SESSION_TIMEOUT")  # 1 hour in seconds
    max_conversation_history: int = Field(50, env="MAX_CONVERSATION_HISTORY")
    
    class Config:
        env_file = ".env"
        case_sensitive = False
    
    def get_llm_provider(self) -> str:
        """Determine which LLM provider to use."""
        if self.gemini_api_key:
            return "gemini"
        else:
            raise ValueError("GEMINI_API_KEY must be provided")


# Global settings instance
settings = Settings()

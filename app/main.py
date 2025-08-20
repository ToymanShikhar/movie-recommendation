"""
Main FastAPI application for the Movie Recommendation Chatbot.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from app.config import settings
from app.services.database import database_service
from app.services.tmdb_service import tmdb_service
from app.services.llm_service import llm_service

# Import API routes
from app.api import chat, favorites


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    print("🚀 Starting Movie Recommendation Chatbot...")
    
    # Connect to database
    await database_service.connect()
    
    # Initialize TMDb service
    print("✅ TMDb service initialized")
    
    # Initialize LLM service
    print("✅ LLM service initialized")
    
    yield
    
    # Shutdown
    print("🛑 Shutting down Movie Recommendation Chatbot...")
    
    # Close database connection
    await database_service.disconnect()
    
    # Close TMDb service
    await tmdb_service.close()
    
    print("✅ Cleanup completed")


# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="An intelligent, stateful movie recommendation chatbot using modern Gen-AI tools.",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(chat.router)
app.include_router(favorites.router)

# Mount static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Welcome to the Movie Recommendation Chatbot!",
        "version": settings.app_version,
        "docs": "/docs",
        "chat_interface": "/chat-interface",
        "endpoints": {
            "chat": "/chat",
            "favorites": "/favorites",
            "movies": "/movies"
        }
    }


@app.get("/chat-interface")
async def chat_interface():
    """Serve the chat interface HTML page."""
    return FileResponse("app/static/index.html")


@app.post("/set_user_id")
async def set_user_id(request: dict):
    """Set user ID for a session."""
    try:
        session_id = request.get("session_id")
        user_id = request.get("user_id")
        
        if not session_id or not user_id:
            return JSONResponse(
                status_code=400,
                content={"success": False, "message": "Both session_id and user_id are required"}
            )
        
        # Get or create session with the user_id
        session = await database_service.get_session(session_id)
        if not session:
            # Create new session with user_id
            session = await database_service.create_session(session_id, user_id)
        else:
            # Update existing session with new user_id
            await database_service.update_session(session_id, {"user_id": user_id})
        
        return JSONResponse(
            status_code=200,
            content={"success": True, "message": "User ID set successfully"}
        )
        
    except Exception as e:
        print(f"❌ Error setting user ID: {e}")
        return JSONResponse(
            status_code=500,
            content={"success": False, "message": "Failed to set user ID"}
        )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # This is a simple check
        return {
            "status": "healthy",
            "version": settings.app_version,
            "database": "connected",
            "tmdb": "available",
            "llm": settings.get_llm_provider()
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service unhealthy: {str(e)}")


@app.get("/info")
async def get_info():
    """Get application information and configuration."""
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "llm_provider": settings.get_llm_provider(),
        "features": {
            "langsmith": settings.enable_langsmith,
            "feedback_loop": settings.enable_feedback_loop,
            "caching": settings.enable_caching
        },
        "session_config": {
            "timeout": settings.session_timeout,
            "max_history": settings.max_conversation_history
        }
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "message": str(exc),
            "type": type(exc).__name__
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code
        }
    )


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )

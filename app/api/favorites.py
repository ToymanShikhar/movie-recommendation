"""
Favorites API routes for the Movie Recommendation Chatbot.
"""
from fastapi import APIRouter, HTTPException

from app.services.chatbot_agent import chatbot_agent_service
from app.models.user import FavoriteRequest

router = APIRouter(prefix="/favorites", tags=["favorites"])


@router.get("/{session_id}")
async def get_favorites(session_id: str):
    """
    Get user's favorite movies for a session.
    """
    try:
        favorites = await chatbot_agent_service.get_favorites(session_id)
        return {
            "session_id": session_id,
            "favorites": favorites,
            "count": len(favorites)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting favorites: {str(e)}")



@router.post("/{session_id}/{movie_id}")
async def add_favorite(session_id: str, movie_id: int):
    """
    Add a movie to favorites.
    """
    try:
        request = FavoriteRequest(
            session_id=session_id,
            movie_id=movie_id,
            action="add"
        )
        result = await chatbot_agent_service.manage_favorites(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error adding favorite: {str(e)}")


@router.delete("/{session_id}/{movie_id}")
async def remove_favorite(session_id: str, movie_id: int):
    """
    Remove a movie from favorites.
    """
    try:
        request = FavoriteRequest(
            session_id=session_id,
            movie_id=movie_id,
            action="remove"
        )
        result = await chatbot_agent_service.manage_favorites(request)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error removing favorite: {str(e)}")




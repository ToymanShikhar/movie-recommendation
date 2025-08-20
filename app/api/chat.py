"""
Chat API routes for the Movie Recommendation Chatbot.
"""
from fastapi import APIRouter, HTTPException

from app.services.chatbot_agent import chatbot_agent_service
from app.models.user import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint for movie recommendations.
    
    Send a message to the chatbot and receive a response with potential movie recommendations.
    """
    try:
        response = await chatbot_agent_service.process_message(request)
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat message: {str(e)}")




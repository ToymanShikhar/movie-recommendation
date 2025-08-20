"""
Main chatbot service that orchestrates all components.
"""
from datetime import datetime
from typing import List, Optional, Dict, Any, TypedDict, Annotated

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver

from app.services.database import database_service
from app.services.tmdb_service import tmdb_service
from app.services.llm_service import llm_service
from app.models.user import (
    UserSession, Message, Movie, Feedback, UserPreferences,
    ChatRequest, ChatResponse, FavoriteRequest
)
from app.config import settings


# Define the state for LangGraph
class ChatState(TypedDict):
    session: UserSession
    request_message: str
    conversation_history: List[Message]
    session_preferences: UserPreferences
    extracted_data: Optional[Dict[str, Any]]
    response: Optional[ChatResponse]


class ChatbotAgentService:
    """Main service for handling chatbot interactions."""
    
    def __init__(self):
        self.db_service = database_service
        self.tmdb_service = tmdb_service
        self.llm_service = llm_service
        self._setup_langgraph()
    
    def _setup_langgraph(self):
        """Setup LangGraph workflow with parameter extraction."""
        # Create the state graph
        workflow = StateGraph(ChatState)
        
        # Add all nodes including parameter extraction
        workflow.add_node("start", self._start_node)
        workflow.add_node("extract_parameters", self._extract_parameters_node)
        workflow.add_node("clarification", self._clarification_node)
        workflow.add_node("feedback", self._feedback_node)
        workflow.add_node("feedback_clarification", self._feedback_clarification_node)
        workflow.add_node("favorite", self._favorite_node)
        workflow.add_node("movie_request", self._movie_request_node)
        
        # Set the entry point
        workflow.set_entry_point("start")
        
        # Always extract parameters first
        workflow.add_edge("start", "extract_parameters")
        
        # Route from parameter extraction based on intent
        workflow.add_conditional_edges(
            "extract_parameters",
            self._route_intent,
            {
                "clarification": "clarification",
                "feedback": "feedback",
                "feedback_clarification": "feedback_clarification",
                "favorite": "favorite",
                "movie_request": "movie_request"
            }
        )
        
        # All handler nodes end the workflow
        workflow.add_edge("clarification", END)
        workflow.add_edge("feedback", END)
        workflow.add_edge("feedback_clarification", END)
        workflow.add_edge("favorite", END)
        workflow.add_edge("movie_request", END)
        
        # Compile the workflow
        self.intent_router = workflow.compile()
    
    async def _start_node(self, state: ChatState) -> ChatState:
        """Start node that just passes through the state."""
        return state
    
    def _route_intent(self, state: ChatState) -> str:
        """Route to the appropriate intent handler based on extracted data."""
        extracted_data = state["extracted_data"]
        
        if extracted_data.get("requires_clarification", False):
            return "clarification"
        elif extracted_data.get("intent") == "feedback":
            return "feedback"
        elif extracted_data.get("intent") == "feedback_clarification":
            return "feedback_clarification"
        elif extracted_data.get("intent") == "favorite":
            return "favorite"
        else:
            return "movie_request"
    
    async def _extract_parameters_node(self, state: ChatState) -> ChatState:
        """Extract parameters and intent from user message."""
        request_message = state["request_message"]
        conversation_history = state["conversation_history"]
        session_id = state["session"].session_id
        
        print(f"🔍 Extracting parameters for: {request_message}")
        
        # Extract parameters using LLM service
        extracted_data = await self.llm_service.extract_parameters(
            request_message, conversation_history, session_id
        )
        
        print(f"🔍 Extracted data: {extracted_data}")
        
        # Update state with extracted data
        state["extracted_data"] = extracted_data
        return state
    
    async def _clarification_node(self, state: ChatState) -> ChatState:
        """Handle clarification requests."""
        session = state["session"]
        extracted_data = state["extracted_data"]
        
        clarification_question = extracted_data.get("clarification_question")
        if not clarification_question:
            clarification_question = "Could you tell me more about what kind of movies you enjoy?"
        
        response = ChatResponse(
            session_id=session.session_id,
            message=clarification_question,
            intent="clarification",
            confidence=extracted_data.get("confidence", 0.5),
            requires_clarification=True
        )
        
        state["response"] = response
        return state
    
    async def _feedback_node(self, state: ChatState) -> ChatState:
        """Handle user feedback about movies."""
        session = state["session"]
        request_message = state["request_message"]
        
        response = await self._handle_feedback(session, request_message)
        state["response"] = response
        return state
    
    async def _feedback_clarification_node(self, state: ChatState) -> ChatState:
        """Handle feedback clarification when multiple movies match."""
        session = state["session"]
        request_message = state["request_message"]
        
        response = await self._handle_feedback_clarification(session, request_message)
        state["response"] = response
        return state
    
    async def _favorite_node(self, state: ChatState) -> ChatState:
        """Handle favorite movie requests."""
        session = state["session"]
        request_message = state["request_message"]
        
        response = await self._handle_favorite_request(session, request_message)
        state["response"] = response
        return state
    
    async def _movie_request_node(self, state: ChatState) -> ChatState:
        """Handle movie recommendation requests."""
        session = state["session"]
        extracted_data = state["extracted_data"]
        session_preferences = state["session_preferences"]
        
        response = await self._handle_movie_request(session, extracted_data, session_preferences)
        state["response"] = response
        return state

    async def process_message(self, request: ChatRequest) -> ChatResponse:
        """Process a user message and return a response."""
        try:
            # Generate session ID if not provided
            session_id = request.session_id or f"session_{datetime.utcnow().strftime('%Y%m%d_%H%M%S_%f')}"
            
            # Use provided user_id (required)
            if not request.user_id:
                return ChatResponse(
                    session_id=session_id,
                    message="Please provide a user_id to continue.",
                    intent="error",
                    confidence=0.0,
                    requires_clarification=False
                )
            
            user_id = request.user_id
            print(f"🔍 Processing message for session: {session_id}, user: {user_id}")
            
            # Get or create session
            session = await self.db_service.get_session(session_id)
            if not session:
                try:
                    session = await self.db_service.create_session(session_id, user_id)
                except Exception as e:
                    print(f"❌ Error creating session {session_id}: {e}")
                    # Return error response if session creation fails
                    return ChatResponse(
                        session_id=session_id,
                        message="I'm having trouble starting a new conversation. Please try again.",
                        intent="error",
                        confidence=0.0,
                        requires_clarification=False
                    )
            
            # Ensure session is valid
            if not session:
                return ChatResponse(
                    session_id=session_id,
                    message="I'm having trouble with your session. Please try again.",
                    intent="error",
                    confidence=0.0,
                    requires_clarification=False
                )
            
            # Add user message to conversation history
            user_message = Message(
                session_id=session_id,
                sender="user",
                content=request.message,
                timestamp=datetime.utcnow()
            )
            await self.db_service.add_message_to_session(session_id, user_message)
            
            # Use only session-specific preferences 
            session_preferences = session.preferences
            print(f"🔍 Using session preferences: {len(session_preferences.genres)} genres")
            
            # Use LangGraph to route and process the intent (includes parameter extraction)
            initial_state = ChatState(
                session=session,
                request_message=request.message,
                conversation_history=session.conversation_history if session.conversation_history else [],
                session_preferences=session_preferences,
                extracted_data=None,
                response=None
            )
            
            # Execute the LangGraph workflow
            result = await self.intent_router.ainvoke(initial_state)
            response = result["response"]
            
            # Get extracted data from the result for logging
            extracted_data = result.get("extracted_data", {})
            
            # Add bot response to conversation history
            bot_message = Message(
                session_id=session_id,
                sender="bot",
                content=response.message,
                intent=response.intent,
                confidence=response.confidence,
                timestamp=datetime.utcnow()
            )
            await self.db_service.add_message_to_session(session_id, bot_message)
            
            # Trace the conversation with LangSmith
            try:
                await self.llm_service.trace_conversation(
                    session_id=session_id,
                    input_text=request.message,
                    output_text=response.message,
                    metadata={
                        "user_id": user_id,
                        "intent": response.intent,
                        "confidence": response.confidence,
                        "requires_clarification": response.requires_clarification,
                        "extracted_entities": extracted_data.get("entities", {}),
                        "processing_steps": [
                            "parameter_extraction",
                            "intent_detection",
                            "response_generation"
                        ]
                    }
                )
            except Exception as e:
                print(f"⚠️ LangSmith tracing failed: {e}")
            
            return response
        
        except Exception as e:
            print(f"❌ Error processing message: {e}")
            return ChatResponse(
                session_id=session_id if 'session_id' in locals() else "unknown",
                message="I'm having trouble processing your message. Please try again.",
                intent="error",
                confidence=0.0,
                requires_clarification=False
            )
    
    async def _handle_clarification(self, session: UserSession, extracted_data: Dict[str, Any]) -> ChatResponse:
        """Handle clarification requests."""
        clarification_question = extracted_data.get("clarification_question")
        if not clarification_question:
            clarification_question = "Could you tell me more about what kind of movies you enjoy?"
        
        return ChatResponse(
            session_id=session.session_id,
            message=clarification_question,
            intent="clarification",
            confidence=extracted_data.get("confidence", 0.5),
            requires_clarification=True
        )
    
    async def _handle_movie_request(self, session: UserSession, extracted_data: Dict[str, Any], session_preferences: UserPreferences) -> ChatResponse:
        """Handle movie recommendation requests."""
        try:
            # Update preferences based on extracted entities
            entities = extracted_data.get("entities", {})
            updated_preferences = self._update_preferences_from_entities(session_preferences, entities)
            
            # Check if we have enough information for recommendations
            if self._has_sufficient_preferences(updated_preferences):
                # Get already recommended movie IDs to avoid duplicates
                already_recommended_ids = [movie.id for movie in session.recommendation_history]
                print(f"🤖 Chatbot: Session has {len(already_recommended_ids)} already recommended movies")
                
                # Get user feedback for better recommendations
                user_feedback = []
                try:
                    user_feedback = await self.db_service.get_user_feedback(session.user_id)
                    print(f"🤖 Chatbot: Retrieved {len(user_feedback)} feedback items for user {session.user_id}")
                except Exception as e:
                    print(f"⚠️ Chatbot: Error getting user feedback: {e}")
                
                # Get movie recommendations with intelligent reranking, considering user feedback
                recommendations = await self.tmdb_service.get_movies_by_preferences_ranked(
                    updated_preferences, limit=5, exclude_movie_ids=already_recommended_ids, user_feedback=user_feedback
                )
                
                # Trace movie search
                try:
                    await self.llm_service.trace_movie_search(
                        session_id=session.session_id,
                        preferences=updated_preferences.model_dump(),
                        movies_found=recommendations,
                        metadata={
                            "user_id": session.user_id,
                            "already_recommended_count": len(already_recommended_ids),
                            "user_feedback_count": len(user_feedback),
                            "search_criteria": entities
                        }
                    )
                except Exception as e:
                    print(f"⚠️ LangSmith movie search tracing failed: {e}")
                
                # Add recommendations to session history
                for movie in recommendations:
                    await self.db_service.add_recommendation_to_session(session.session_id, movie)
                
                # Generate response
                if not recommendations:
                    # No new movies found, all have been recommended
                    response_text = "I've already recommended all the movies I can find for your preferences. Would you like to try different criteria or explore a new genre?"
                else:
                    context = {
                        "context": f"User requested movie recommendations with preferences: {entities}",
                        "recommendations_count": len(recommendations),
                        "feedback_considered": len(user_feedback) > 0
                    }
                    
                    response_text = await self.llm_service.generate_response(
                        context, updated_preferences, recommendations
                    )
                
                # Update session preferences
                await self.db_service.update_preferences(session.session_id, updated_preferences)
                
                return ChatResponse(
                    session_id=session.session_id,
                    message=response_text,
                    recommendations=recommendations if recommendations else None,
                    intent="movie_recommendation",
                    confidence=extracted_data.get("confidence", 0.8),
                    requires_clarification=False
                )
            else:
                # Need more information
                missing_info = self._get_missing_preferences(updated_preferences)
                clarification_question = await self.llm_service.generate_clarification_question(missing_info)
                
                # Update preferences with what we have
                await self.db_service.update_preferences(session.session_id, updated_preferences)
                
                return ChatResponse(
                    session_id=session.session_id,
                    message=clarification_question,
                    intent="clarification",
                    confidence=extracted_data.get("confidence", 0.6),
                    requires_clarification=True
                )
        except Exception as e:
            print(f"❌ Error handling movie request: {e}")
            return ChatResponse(
                session_id=session.session_id,
                message="I'm having trouble finding movies for you. Please try again with different preferences.",
                intent="error",
                confidence=0.0,
                requires_clarification=False
            )
    
    async def _handle_feedback(self, session: UserSession, message: str) -> ChatResponse:
        """Handle user feedback about movies."""
        try:
            print(f"🔍 Processing feedback: {message}")
            
            # Extract movie mentioned in feedback
            feedback_analysis = await self.llm_service.process_feedback(message, None, session.recommendation_history)
            print(f"🔍 Feedback analysis: {feedback_analysis}")
            
            movie_mentioned = feedback_analysis.get("movie_mentioned")
            confidence = feedback_analysis.get("confidence", 0.5)
            
            print(f"🔍 Movie mentioned: {movie_mentioned}, Confidence: {confidence}")
            
            if movie_mentioned and confidence > 0.3:
                # First, try to find the movie in recommended movies from this session
                print(f"🔍 Looking for movie in recommended movies: {movie_mentioned}")
                recommended_movies = session.recommendation_history
                print(f"🔍 Session has {len(recommended_movies)} recommended movies")
                
                # Search for matches in recommended movies
                matched_recommended = []
                for movie in recommended_movies:
                    # Check if movie title contains the mentioned movie name (case-insensitive)
                    if movie_mentioned.lower() in movie.title.lower() or movie.title.lower() in movie_mentioned.lower():
                        matched_recommended.append(movie)
                        print(f"🔍 Found match in recommended: {movie.title}")
                
                if matched_recommended:
                    if len(matched_recommended) == 1:
                        # Single match found in recommended movies
                        movie = matched_recommended[0]
                        print(f"✅ Found movie in recommended: {movie.title}")
                        
                        # Save feedback for this movie
                        rating = feedback_analysis.get("rating", 3)
                        feedback_type = feedback_analysis.get("feedback_type", "neutral")
                        
                        print(f"🔍 Saving feedback: movie_id={movie.id}, rating={rating}, feedback_type={feedback_type}")
                        
                        success = await self.save_feedback(
                            session.session_id, 
                            movie.id, 
                            rating, 
                            feedback_type, 
                            message
                        )
                        
                        print(f"🔍 Feedback save result: {success}")
                        
                        if success:
                            response_text = f"Thank you for your feedback about '{movie.title}'! I'll use this to provide better recommendations in the future."
                        else:
                            response_text = f"Thank you for your feedback about '{movie.title}'!"
                        
                        return ChatResponse(
                            session_id=session.session_id,
                            message=response_text,
                            intent="feedback",
                            confidence=confidence,
                            requires_clarification=False
                        )
                    
                    elif len(matched_recommended) > 1:
                        # Multiple matches found in recommended movies - ask for clarification
                        print(f"🔍 Multiple matches found in recommended: {[m.title for m in matched_recommended]}")
                        
                        movie_options = "\n".join([f"{i+1}. {movie.title} ({movie.release_date[:4] if movie.release_date else 'N/A'})" for i, movie in enumerate(matched_recommended[:3])])
                        
                        response_text = f"I found several recommended movies that might match '{movie_mentioned}'. Which one did you mean?\n\n{movie_options}\n\nPlease reply with the number (1, 2, or 3) or the exact movie title."
                        
                        # Store the potential matches in session for later processing
                        candidates_data = []
                        for movie in matched_recommended[:3]:
                            try:
                                movie_dict = movie.model_dump()
                                candidates_data.append(movie_dict)
                                print(f"🔍 Converted movie to dict: {movie.title} -> {movie_dict.get('title', 'No title')}")
                            except Exception as e:
                                print(f"❌ Error converting movie {movie.title} to dict: {e}")
                                continue
                        
                        session.pending_feedback = {
                            "original_message": message,
                            "feedback_analysis": feedback_analysis,
                            "candidates": candidates_data
                        }
                        
                        print(f"🔍 Storing pending_feedback: {session.pending_feedback}")
                        
                        # Save the pending feedback to the database
                        await self.db_service.update_session(session.session_id, pending_feedback=session.pending_feedback)
                        
                        return ChatResponse(
                            session_id=session.session_id,
                            message=response_text,
                            intent="feedback_clarification",
                            confidence=confidence,
                            requires_clarification=True
                        )
                
                # If no matches found in recommended movies, try TMDb search as fallback
                print(f"🔍 No matches found in recommended movies, trying TMDb search: {movie_mentioned}")
                movies = await self.tmdb_service.fuzzy_search_movies(movie_mentioned)
                
                if movies:
                    if len(movies) == 1:
                        # Single match found in TMDb
                        movie = movies[0]
                        print(f"✅ Found movie in TMDb: {movie.title}")
                        
                        # Save feedback for this movie
                        rating = feedback_analysis.get("rating", 3)
                        feedback_type = feedback_analysis.get("feedback_type", "neutral")
                        
                        print(f"🔍 Saving feedback: movie_id={movie.id}, rating={rating}, feedback_type={feedback_type}")
                        
                        success = await self.save_feedback(
                            session.session_id, 
                            movie.id, 
                            rating, 
                            feedback_type, 
                            message
                        )
                        
                        print(f"🔍 Feedback save result: {success}")
                        
                        if success:
                            response_text = f"Thank you for your feedback about '{movie.title}'! I'll use this to provide better recommendations in the future."
                        else:
                            response_text = f"Thank you for your feedback about '{movie.title}'!"
                        
                        return ChatResponse(
                            session_id=session.session_id,
                            message=response_text,
                            intent="feedback",
                            confidence=confidence,
                            requires_clarification=False
                        )
                    
                    elif len(movies) > 1:
                        # Multiple matches found in TMDb - ask for clarification
                        print(f"🔍 Multiple matches found in TMDb: {[m.title for m in movies[:3]]}")
                        
                        movie_options = "\n".join([f"{i+1}. {movie.title} ({movie.release_date[:4] if movie.release_date else 'N/A'})" for i, movie in enumerate(movies[:3])])
                        
                        response_text = f"I found several movies that might match '{movie_mentioned}'. Which one did you mean?\n\n{movie_options}\n\nPlease reply with the number (1, 2, or 3) or the exact movie title."
                        
                        # Store the potential matches in session for later processing
                        candidates_data = []
                        for movie in movies[:3]:
                            try:
                                movie_dict = movie.model_dump()
                                candidates_data.append(movie_dict)
                                print(f"🔍 Converted movie to dict: {movie.title} -> {movie_dict.get('title', 'No title')}")
                            except Exception as e:
                                print(f"❌ Error converting movie {movie.title} to dict: {e}")
                                continue
                        
                        session.pending_feedback = {
                            "original_message": message,
                            "feedback_analysis": feedback_analysis,
                            "candidates": candidates_data
                        }
                        
                        print(f"🔍 Storing pending_feedback: {session.pending_feedback}")
                        
                        # Save the pending feedback to the database
                        await self.db_service.update_session(session.session_id, pending_feedback=session.pending_feedback)
                        
                        return ChatResponse(
                            session_id=session.session_id,
                            message=response_text,
                            intent="feedback_clarification",
                            confidence=confidence,
                            requires_clarification=True
                        )
                
                else:
                    # No movie found in either recommended or TMDb
                    print(f"❌ No movie found for: {movie_mentioned}")
                    if recommended_movies:
                        recommended_titles = [m.title for m in recommended_movies[:5]]
                        response_text = f"I couldn't find a movie called '{movie_mentioned}' in the movies I recommended. Here are the movies I recommended: {', '.join(recommended_titles)}. Could you please check the spelling or let me know which movie you're referring to?"
                    else:
                        response_text = f"I couldn't find a movie called '{movie_mentioned}'. Could you please check the spelling or provide more details about the movie you're referring to?"
                    
                    return ChatResponse(
                        session_id=session.session_id,
                        message=response_text,
                        intent="feedback_clarification",
                        confidence=0.3,
                        requires_clarification=True
                    )
            
            else:
                # No specific movie mentioned or low confidence
                print(f"❌ No movie mentioned or low confidence: movie_mentioned={movie_mentioned}, confidence={confidence}")
                
                # If there are recommended movies, show them to help the user
                if session.recommendation_history:
                    recommended_titles = [m.title for m in session.recommendation_history[:5]]
                    response_text = f"I'm not sure which movie you're referring to. Here are the movies I recommended: {', '.join(recommended_titles)}. Could you please specify which movie you'd like to give feedback about?"
                else:
                    response_text = "I'm not sure which movie you're referring to. Could you please specify the movie title you'd like to give feedback about?"
                
                return ChatResponse(
                    session_id=session.session_id,
                    message=response_text,
                    intent="feedback_clarification",
                    confidence=0.3,
                    requires_clarification=True
                )
        
        except Exception as e:
            print(f"❌ Error handling feedback: {e}")
            return ChatResponse(
                session_id=session.session_id,
                message="I'm having trouble processing your feedback. Could you please try again?",
                intent="error",
                confidence=0.3,
                requires_clarification=False
            )
    
    async def _handle_feedback_clarification(self, session: UserSession, message: str) -> ChatResponse:
        """Handle feedback clarification when multiple movies match."""
        try:
            print(f"🔍 Handling feedback clarification: {message}")
            
            if not session.pending_feedback:
                return ChatResponse(
                    session_id=session.session_id,
                    message="I'm sorry, I lost track of the feedback context. Could you please provide your feedback again?",
                    intent="error",
                    confidence=0.3,
                    requires_clarification=False
                )
            
            pending_feedback = session.pending_feedback
            candidates_data = pending_feedback.get("candidates", [])
            original_message = pending_feedback.get("original_message", "")
            feedback_analysis = pending_feedback.get("feedback_analysis", {})
            
            # Convert candidates back to Movie objects
            candidates = []
            for candidate_data in candidates_data:
                try:
                    if isinstance(candidate_data, dict):
                        candidate = Movie(**candidate_data)
                        candidates.append(candidate)
                    else:
                        candidates.append(candidate_data)
                except Exception as e:
                    print(f"❌ Error converting candidate data: {e}")
                    continue
            
            # Try to match user's response to one of the candidates
            selected_movie = None
            
            # Check if user provided a number
            if message.strip().isdigit():
                index = int(message.strip()) - 1
                if 0 <= index < len(candidates):
                    selected_movie = candidates[index]
                    print(f"✅ User selected movie by number: {selected_movie.title}")
            
            # Check if user provided the exact title
            if not selected_movie:
                for candidate in candidates:
                    if message.lower().strip() in candidate.title.lower() or candidate.title.lower() in message.lower().strip():
                        selected_movie = candidate
                        print(f"✅ User selected movie by title: {selected_movie.title}")
                        break
            
            if selected_movie:
                # Save feedback for the selected movie
                rating = feedback_analysis.get("rating", 3)
                feedback_type = feedback_analysis.get("feedback_type", "neutral")
                
                success = await self.save_feedback(
                    session.session_id,
                    selected_movie.id,
                    rating,
                    feedback_type,
                    original_message
                )
                
                # Clear pending feedback
                session.pending_feedback = None
                await self.db_service.update_session(session.session_id, pending_feedback=None)
                
                if success:
                    response_text = f"Thank you for your feedback about '{selected_movie.title}'! I'll use this to provide better recommendations in the future."
                else:
                    response_text = f"Thank you for your feedback about '{selected_movie.title}'!"
                
                return ChatResponse(
                    session_id=session.session_id,
                    message=response_text,
                    intent="feedback",
                    confidence=0.8,
                    requires_clarification=False
                )
            
            else:
                # User's response doesn't match any candidates
                movie_options = "\n".join([f"{i+1}. {movie.title} ({movie.release_date[:4]})" for i, movie in enumerate(candidates)])
                
                response_text = f"I'm not sure which movie you mean. Please choose from these options:\n\n{movie_options}\n\nOr type the exact movie title."
                
                return ChatResponse(
                    session_id=session.session_id,
                    message=response_text,
                    intent="feedback_clarification",
                    confidence=0.3,
                    requires_clarification=True
                )
        
        except Exception as e:
            print(f"❌ Error handling feedback clarification: {e}")
            return ChatResponse(
                session_id=session.session_id,
                message="I'm having trouble processing your feedback. Could you please try again?",
                intent="error",
                confidence=0.3,
                requires_clarification=False
            )
    
    async def _handle_favorite_request(self, session: UserSession, message: str) -> ChatResponse:
        """Handle favorite movie requests."""
        try:
            # This would need more sophisticated parsing in a real implementation
            response_text = "I understand you want to manage your favorites. You can use the favorites API to add or remove movies from your list."
            
            return ChatResponse(
                session_id=session.session_id,
                message=response_text,
                intent="favorite",
                confidence=0.6,
                requires_clarification=False
            )
        
        except Exception as e:
            print(f"❌ Error handling favorite request: {e}")
            return ChatResponse(
                session_id=session.session_id,
                message="I'm having trouble with favorites right now. Please try again later.",
                intent="error",
                confidence=0.3,
                requires_clarification=False
            )
    
    def _update_preferences_from_entities(self, current_preferences: UserPreferences, entities: Dict[str, Any]) -> UserPreferences:
        """Update user preferences based on extracted entities."""
        updated_preferences = current_preferences.model_copy()
        
        if "genres" in entities:
            updated_preferences.genres.extend(entities["genres"])
            updated_preferences.genres = list(set(updated_preferences.genres))  # Remove duplicates
        
        if "actors" in entities:
            updated_preferences.actors.extend(entities["actors"])
            updated_preferences.actors = list(set(updated_preferences.actors))
        
        if "directors" in entities:
            updated_preferences.directors.extend(entities["directors"])
            updated_preferences.directors = list(set(updated_preferences.directors))
        
        if "mood" in entities:
            updated_preferences.mood = entities["mood"]
        
        if "rating_range" in entities:
            rating_range = entities["rating_range"]
            if len(rating_range) == 2:
                updated_preferences.min_rating = max(0.0, min(rating_range[0], rating_range[1]))
                updated_preferences.max_rating = min(10.0, max(rating_range[0], rating_range[1]))
        
        if "year_range" in entities:
            year_range = entities["year_range"]
            if len(year_range) == 2:
                updated_preferences.year_range = year_range
        
        if "language" in entities:
            updated_preferences.language = entities["language"]
        
        return updated_preferences
    
    def _has_sufficient_preferences(self, preferences: UserPreferences) -> bool:
        """Check if we have enough information to make recommendations."""
        # At minimum, we need some basic preferences
        has_genres = len(preferences.genres) > 0
        has_actors = len(preferences.actors) > 0
        has_rating_range = preferences.min_rating > 0.0 or preferences.max_rating < 10.0
        
        return has_genres or has_actors or has_rating_range or preferences.mood
    
    def _get_missing_preferences(self, preferences: UserPreferences) -> List[str]:
        """Get list of missing preference information."""
        missing = []
        
        if not preferences.genres:
            missing.append("movie genres")
        if not preferences.actors:
            missing.append("favorite actors")
        if preferences.min_rating == 0.0 and preferences.max_rating == 10.0:
            missing.append("rating preferences")
        if not preferences.mood:
            missing.append("mood or tone preferences")
        
        return missing
    
    async def manage_favorites(self, request: FavoriteRequest) -> Dict[str, Any]:
        """Manage user favorites."""
        try:
            print(f"🔍 Managing favorites: action={request.action}, session={request.session_id}, movie_id={request.movie_id}")
            
            # Get session to find user_id
            session = await self.db_service.get_session(request.session_id)
            if not session:
                return {"success": False, "message": "Session not found"}
            
            user_id = session.user_id
            
            if request.action == "add":
                # Get movie details
                print(f"🔍 Getting movie details for ID: {request.movie_id}")
                movie = await self.tmdb_service.get_movie_details(request.movie_id)
                if movie:
                    print(f"🔍 Found movie: {movie.title}")
                    success = await self.db_service.add_user_favorite(user_id, movie)
                    return {
                        "success": success,
                        "message": f"Added {movie.title} to favorites" if success else "Movie already in favorites"
                    }
                else:
                    print(f"❌ Movie not found for ID: {request.movie_id}")
                    return {"success": False, "message": "Movie not found"}
            
            elif request.action == "remove":
                success = await self.db_service.remove_user_favorite(user_id, request.movie_id)
                return {
                    "success": success,
                    "message": "Removed from favorites" if success else "Movie not in favorites"
                }
            
            else:
                print(f"❌ Invalid action: {request.action}")
                return {"success": False, "message": "Invalid action"}
        
        except Exception as e:
            print(f"❌ Error managing favorites: {e}")
            return {"success": False, "message": "Error managing favorites"}
    
    async def get_favorites(self, session_id: str) -> List[Movie]:
        """Get user's favorite movies."""
        try:
            print(f"🔍 Chatbot: Getting favorites for session: {session_id}")
            
            # Get session to find user_id
            session = await self.db_service.get_session(session_id)
            if not session:
                print(f"❌ Session {session_id} not found")
                return []
            
            user_id = session.user_id
            favorites = await self.db_service.get_user_favorites(user_id)
            print(f"🔍 Chatbot: Retrieved {len(favorites)} favorites for user {user_id}")
            return favorites
        except Exception as e:
            print(f"❌ Error getting favorites: {e}")
            return []
    
    async def save_feedback(self, session_id: str, movie_id: int, rating: int, feedback_type: str, comment: str = None) -> bool:
        """Save user feedback about a movie."""
        try:
            print(f"🔍 Saving feedback: session_id={session_id}, movie_id={movie_id}, rating={rating}, feedback_type={feedback_type}")
            
            # Get session to find user_id
            session = await self.db_service.get_session(session_id)
            if not session:
                print(f"❌ Session {session_id} not found")
                return False
            
            user_id = session.user_id
            print(f"🔍 Found user_id: {user_id}")
            
            # Get movie details for similarity calculation
            movie_details = await self.tmdb_service.get_movie_details(movie_id)
            movie_title = movie_details.title if movie_details else None
            movie_genres = movie_details.genres if movie_details else []
            movie_actors = movie_details.actors if movie_details else []
            movie_director = movie_details.director if movie_details else None
            movie_rating = movie_details.rating if movie_details else None
            movie_year = int(movie_details.release_date[:4]) if movie_details and movie_details.release_date else None
            
            feedback = Feedback(
                session_id=session_id,
                movie_id=movie_id,
                rating=rating,
                feedback_type=feedback_type,
                comment=comment,
                timestamp=datetime.utcnow(),
                movie_title=movie_title,
                movie_genres=movie_genres,
                movie_actors=movie_actors,
                movie_director=movie_director,
                movie_rating=movie_rating,
                movie_year=movie_year
            )
            
            print(f"🔍 Created feedback object: {feedback.model_dump()}")
            
            # Save to user profile (user-specific, persistent - used for recommendations)
            print(f"🔍 Saving feedback to user profile...")
            user_success = await self.db_service.save_user_feedback(user_id, feedback)
            print(f"🔍 User feedback save result: {user_success}")
            
            # Update user preferences based on feedback if enabled
            if user_success and settings.enable_feedback_loop:
                await self._update_user_preferences_from_feedback(user_id, feedback)
            
            print(f"🔍 Final feedback save result: {user_success}")
            return user_success
        
        except Exception as e:
            print(f"❌ Error saving feedback: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    async def _update_user_preferences_from_feedback(self, user_id: str, feedback: Feedback):
        """Update user preferences based on feedback (for future learning purposes)."""
        try:
            # Get movie details
            movie = await self.tmdb_service.get_movie_details(feedback.movie_id)
            if not movie:
                return
            
            # For now, we'll just log the feedback for future learning
            # In a real implementation, you might want to store this in a separate learning model
            if feedback.feedback_type == "like" and feedback.rating >= 4:
                print(f"✅ User {user_id} liked '{movie.title}' - Learning: genres={movie.genres}, actors={movie.actors[:3]}")
            elif feedback.feedback_type == "dislike" and feedback.rating <= 2:
                print(f"❌ User {user_id} disliked '{movie.title}' - Learning: avoid genres={movie.genres}, actors={movie.actors[:3]}")
        
        except Exception as e:
            print(f"❌ Error processing user feedback for learning: {e}")


# Global chatbot service instance
chatbot_agent_service = ChatbotAgentService()

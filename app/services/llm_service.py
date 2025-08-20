"""
LLM service for Gemini integration with LangSmith tracing.
"""
import json
from typing import List, Optional, Dict, Any
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client
from langchain.schema import HumanMessage, SystemMessage, AIMessage

from app.config import settings
from app.models.user import UserPreferences, Message


class LLMService:
    """Service for handling LLM operations with Gemini."""
    
    def __init__(self):
        self.llm_provider = settings.get_llm_provider()
        self.llm = None
        self.langsmith_client = None
        self._setup_llm()
        self._setup_langsmith()
    
    def _setup_llm(self):
        """Setup the LLM client based on configuration."""
        try:
            if self.llm_provider == "gemini":
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash",
                    google_api_key=settings.gemini_api_key,
                    temperature=0.7,
                    max_output_tokens=1000
                )
                print("✅ Initialized Google Gemini LLM")
            else:
                raise ValueError(f"Unsupported LLM provider: {self.llm_provider}")
        except Exception as e:
            print(f"❌ Error setting up LLM: {e}")
            raise
    
    def _setup_langsmith(self):
        """Setup LangSmith client for tracing."""
        try:
            if settings.enable_langsmith and settings.langsmith_api_key:
                self.langsmith_client = Client(
                    api_key=settings.langsmith_api_key
                )
                print("✅ Initialized LangSmith client")
            else:
                print("⚠️ LangSmith tracing disabled")
        except Exception as e:
            print(f"❌ Error setting up LangSmith: {e}")
    
    async def extract_parameters(self, message: str, conversation_history: List[Message] = None, session_id: str = None) -> Dict[str, Any]:
        """Extract movie preferences from user message."""
        try:
            system_prompt = """
            You are a movie recommendation assistant. Extract movie preferences from the user's message.
            
            IMPORTANT: Consider the conversation history when extracting preferences. If the user has mentioned preferences in previous messages, include them in your analysis.
            
            You must return ONLY a valid JSON object with the following structure:
            {
                "intent": "movie_request|clarification|feedback|favorite|feedback_clarification",
                "confidence": 0.95,
                "entities": {
                    "genres": ["action", "thriller"],
                    "actors": ["Tom Cruise", "Salman Khan"],
                    "directors": ["Christopher Nolan"],
                    "mood": "excited",
                    "rating_range": [7.0, 10.0],
                    "year_range": [2010, 2023],
                    "language": "en"
                },
                "requires_clarification": false,
                "clarification_question": null
            }
            
            Examples:
            - User: "I love romantic movies" → Bot: "Great! What specific type of romance do you prefer?" → User: "Something with happy endings" → {"intent": "movie_request", "confidence": 0.9, "entities": {"genres": ["romance"], "mood": "happy"}, "requires_clarification": false}
            - "Salman Khan movies" → {"intent": "movie_request", "confidence": 0.9, "entities": {"actors": ["Salman Khan"]}, "requires_clarification": false}
            - "I want action movies" → {"intent": "movie_request", "confidence": 0.9, "entities": {"genres": ["action"]}, "requires_clarification": false}
            - "Show me more movies" → {"intent": "movie_request", "confidence": 0.9, "entities": {}, "requires_clarification": false}
            - "Get me more recommendations" → {"intent": "movie_request", "confidence": 0.9, "entities": {}, "requires_clarification": false}
            - "I loved Mission Impossible!" → {"intent": "feedback", "confidence": 0.9, "entities": {}, "requires_clarification": false}
            - "1" or "2" or "3" (when asked to choose from options) → {"intent": "feedback_clarification", "confidence": 0.9, "entities": {}, "requires_clarification": false}
            - "What kind of movies do you like?" → {"intent": "clarification", "confidence": 0.8, "entities": {}, "requires_clarification": true, "clarification_question": "What kind of movies do you like?"}
            
            Common genres: action, adventure, animation, comedy, crime, documentary, drama, family, fantasy, horror, mystery, romance, sci-fi, thriller, war, western
            
            Return ONLY the JSON object, no additional text.
            """
            
            # Build conversation context with ALL history
            messages = [SystemMessage(content=system_prompt)]
            
            print(f"🔍 LLM: Processing message: '{message}'")
            print(f"🔍 LLM: Full conversation history length: {len(conversation_history) if conversation_history else 0}")
            
            if conversation_history:
                # Using ENTIRE conversation history for full context understanding
                print(f"🔍 LLM: Processing ENTIRE conversation history - {len(conversation_history)} messages:")
                for i, msg in enumerate(conversation_history):
                    print(f"  {i+1}. {msg.sender}: {msg.content[:100]}...")
                    if msg.sender == "user":
                        messages.append(HumanMessage(content=msg.content))
                    else:
                        messages.append(AIMessage(content=msg.content))
            else:
                print(f"🔍 LLM: No conversation history available")
            
            messages.append(HumanMessage(content=message))
            
            # Trace the LLM call
            llm_inputs = {
                "system_prompt": system_prompt,
                "user_message": message,
                "conversation_history_length": len(conversation_history) if conversation_history else 0
            }
            
            # Get LLM response
            response = await self.llm.agenerate([messages])
            response_text = response.generations[0][0].text.strip()
            
            # Debug: Print the raw response
            print(f"🔍 LLM Response: {response_text}")
            
            # Parse JSON response
            try:
                # Try to extract JSON from the response if it's wrapped in other text
                if response_text.startswith('```json'):
                    response_text = response_text[7:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                
                result = json.loads(response_text)
                print(f"✅ Parsed entities: {result.get('entities', {})}")
                
                # Trace the parameter extraction
                if session_id:
                    await self.trace_parameter_extraction(
                        session_id=session_id,
                        message=message,
                        extracted_data=result,
                        conversation_history=conversation_history
                    )
                    
                    # Trace the LLM call
                    await self.trace_llm_call(
                        session_id=session_id,
                        step_name="parameter_extraction_llm",
                        inputs=llm_inputs,
                        outputs={"extracted_data": result, "raw_response": response_text}
                    )
                
                return result
            except json.JSONDecodeError as e:
                print(f"❌ JSON parsing failed: {e}")
                print(f"❌ Raw response: {response_text}")
                
                # Try to extract entities using simple pattern matching as fallback
                entities = self._extract_entities_fallback(message)
                if entities:
                    fallback_result = {
                        "intent": "movie_request",
                        "confidence": 0.7,
                        "entities": entities,
                        "requires_clarification": False
                    }
                    
                    # Trace the fallback extraction
                    if session_id:
                        await self.trace_parameter_extraction(
                            session_id=session_id,
                            message=message,
                            extracted_data=fallback_result,
                            conversation_history=conversation_history
                        )
                    
                    return fallback_result
                
                # Final fallback parsing
                final_fallback = {
                    "intent": "movie_request",
                    "confidence": 0.5,
                    "entities": {},
                    "requires_clarification": True,
                    "clarification_question": "Could you tell me what kind of movies you like?"
                }
                
                # Trace the final fallback
                if session_id:
                    await self.trace_parameter_extraction(
                        session_id=session_id,
                        message=message,
                        extracted_data=final_fallback,
                        conversation_history=conversation_history
                    )
                
                return final_fallback
        
        except Exception as e:
            print(f"❌ Error extracting parameters: {e}")
            return {
                "intent": "movie_request",
                "confidence": 0.3,
                "entities": {},
                "requires_clarification": True,
                "clarification_question": "I'm having trouble understanding. Could you tell me what kind of movies you enjoy?"
            }
    
    def _extract_entities_fallback(self, message: str) -> Dict[str, Any]:
        """Fallback method to extract entities using simple pattern matching."""
        entities = {}
        message_lower = message.lower()
        
        # Check for "more movies" requests
        more_keywords = ["more", "additional", "another", "other", "different", "next"]
        movie_keywords = ["movie", "movies", "film", "films", "recommendation", "recommendations"]
        
        if any(more in message_lower for more in more_keywords) and any(movie in message_lower for movie in movie_keywords):
            # This is a request for more movies, return empty entities to use existing preferences
            print(f"🔍 LLM: Detected 'more movies' request: '{message}'")
            return entities
        
        # Check for feedback clarification (numbers 1-3)
        if message_lower.strip() in ["1", "2", "3"]:
            print(f"🔍 LLM: Detected feedback clarification choice: '{message}'")
            return entities
        
        # Extract actors (common Indian and international actors)
        actors = []
        common_actors = [
            "salman khan", "shah rukh khan", "amir khan", "hritik roshan", "akshay kumar",
            "tom cruise", "leonardo dicaprio", "brad pitt", "johnny depp", "robert downey jr",
            "chris hemsworth", "chris evans", "scarlett johansson", "angelina jolie",
            "jennifer lawrence", "emma watson", "daniel radcliffe", "harry potter",
            "christian bale", "heath ledger", "joker", "batman", "iron man", "captain america"
        ]
        
        for actor in common_actors:
            if actor in message_lower:
                actors.append(actor.title())
        
        if actors:
            entities["actors"] = actors
        
        # Extract genres
        genres = []
        common_genres = [
            "action", "adventure", "animation", "comedy", "crime", "documentary", 
            "drama", "family", "fantasy", "horror", "mystery", "romance", "sci-fi", 
            "thriller", "war", "western", "romantic", "suspense", "biographical"
        ]
        
        for genre in common_genres:
            if genre in message_lower:
                genres.append(genre)
        
        if genres:
            entities["genres"] = genres
        
        # Extract mood
        moods = {
            "excited": ["exciting", "thrilling", "action-packed", "adrenaline", "intense", "high-energy"],
            "relaxed": ["relaxing", "calm", "peaceful", "easy-going", "chill", "laid-back"],
            "happy": ["happy", "cheerful", "upbeat", "joyful", "feel-good", "positive"],
            "romantic": ["romantic", "love", "romance", "sweet", "passionate", "tender"],
            "adventurous": ["adventurous", "exploration", "journey", "quest", "discovery"],
            "funny": ["funny", "comedy", "humorous", "hilarious", "laugh", "amusing"],
            "scary": ["scary", "horror", "frightening", "terrifying", "spooky", "creepy"],
            "sad": ["sad", "emotional", "tearjerker", "melancholic", "touching", "heartbreaking"],
            "mysterious": ["mysterious", "mystery", "suspenseful", "enigmatic", "puzzling"],
            "epic": ["epic", "grand", "spectacular", "legendary", "monumental"],
            "nostalgic": ["nostalgic", "classic", "retro", "vintage", "old-fashioned"],
            "energetic": ["energetic", "dynamic", "lively", "vibrant", "fast-paced"],
            "contemplative": ["contemplative", "thoughtful", "philosophical", "introspective"],
            "uplifting": ["uplifting", "inspiring", "motivational", "encouraging", "heartwarming"]
        }
        
        for mood, keywords in moods.items():
            if any(keyword in message_lower for keyword in keywords):
                entities["mood"] = mood
                break
        
        return entities
    
    def _extract_movie_name_fallback(self, feedback_text: str, recommended_movies: List[Any] = None) -> Optional[str]:
        """Fallback method to extract movie names from feedback text."""
        try:
            feedback_lower = feedback_text.lower()
            
            # First, try to match against recommended movies if available
            if recommended_movies:
                print(f"🔍 Checking against {len(recommended_movies)} recommended movies")
                for movie in recommended_movies:
                    movie_title_lower = movie.title.lower()
                    # Check if the movie title is mentioned in the feedback
                    if movie_title_lower in feedback_lower or any(word in movie_title_lower for word in feedback_lower.split() if len(word) > 2):
                        print(f"🔍 Found match in recommended movies: {movie.title}")
                        return movie.title
            
            # Common patterns for movie mentions
            patterns = [
                r"i (?:liked|loved|enjoyed|hated|disliked) (.+?)(?:\s+movie|\s+film|$)",
                r"(.+?)(?:\s+movie|\s+film) (?:was|is) (?:great|amazing|terrible|bad|good)",
                r"i watched (.+?)(?:\s+movie|\s+film|$)",
                r"(.+?) (?:was|is) (?:great|amazing|terrible|bad|good|awesome)",
                r"the (.+?) (?:movie|film)",
                r"this (.+?) (?:movie|film)",  # "this dead again movie"
                r"i like this (.+?) (?:movie|film)",  # "i like this dead again movie"
                r"i love this (.+?) (?:movie|film)",  # "i love this dead again movie"
                r"i (?:like|love) (.+?) (?:movie|film)",  # "i like dead again movie"
            ]
            
            import re
            for pattern in patterns:
                match = re.search(pattern, feedback_lower)
                if match:
                    movie_name = match.group(1).strip()
                    if len(movie_name) > 2:  # Avoid very short matches
                        # Clean up the movie name
                        movie_name = movie_name.replace("the ", "").replace("movie", "").replace("film", "").strip()
                        if movie_name:
                            print(f"🔍 Extracted movie name: '{movie_name}' from pattern: {pattern}")
                            return movie_name.title()
            
            # If no pattern match, try to extract words that might be movie titles
            words = feedback_text.split()
            potential_titles = []
            
            for i, word in enumerate(words):
                # Look for capitalized words that might be movie titles
                if word[0].isupper() and len(word) > 2:
                    # Check if next word is also capitalized (multi-word title)
                    if i + 1 < len(words) and words[i + 1][0].isupper():
                        potential_titles.append(f"{word} {words[i + 1]}")
                    else:
                        potential_titles.append(word)
            
            if potential_titles:
                # Return the longest potential title
                longest_title = max(potential_titles, key=len)
                print(f"🔍 Extracted potential movie title: '{longest_title}'")
                return longest_title
            
            return None
            
        except Exception as e:
            print(f"❌ Error in movie name fallback extraction: {e}")
            return None
    
    async def generate_response(
        self, 
        context: Dict[str, Any], 
        preferences: UserPreferences,
        recommendations: List[Any] = None
    ) -> str:
        """Generate conversational response based on context and preferences."""
        try:
            system_prompt = """
            You are a friendly and knowledgeable movie recommendation assistant. 
            Your goal is to help users find great movies they'll enjoy.
            
            Guidelines:
            - Be conversational and engaging
            - Ask clarifying questions when needed
            - Provide personalized recommendations
            - Explain why you're recommending specific movies
            - Be enthusiastic about movies
            - Keep responses concise but informative
            """
            
            # Build context for the LLM
            context_prompt = f"""
            Current user preferences:
            - Genres: {', '.join(preferences.genres) if preferences.genres else 'Any'}
            - Actors: {', '.join(preferences.actors) if preferences.actors else 'Any'}
            - Rating range: {preferences.min_rating}-{preferences.max_rating}
            - Language: {preferences.language}
            - Mood: {preferences.mood if preferences.mood else 'Any'}
            
            Context: {context.get('context', '')}
            """
            
            if recommendations:
                movies_text = "\n".join([
                    f"- {movie.title} ({movie.release_date[:4]}) - Rating: {movie.rating}/10 - {', '.join(movie.genres)}"
                    for movie in recommendations[:5]
                ])
                context_prompt += f"\n\nRecommended movies:\n{movies_text}"
            
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_prompt)
            ]
            
            # Get LLM response
            response = await self.llm.agenerate([messages])
            return response.generations[0][0].text.strip()
        
        except Exception as e:
            print(f"❌ Error generating response: {e}")
            return "I'm having trouble generating a response right now. Could you try again?"
    
    async def generate_clarification_question(self, missing_info: List[str]) -> str:
        """Generate a clarification question based on missing information."""
        try:
            system_prompt = """
            Generate a friendly clarification question to help understand the user's movie preferences.
            Be conversational and specific about what information you need.
            """
            
            context_prompt = f"""
            The user hasn't provided information about: {', '.join(missing_info)}
            
            Generate a question to ask for this missing information.
            """
            
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_prompt)
            ]
            
            response = await self.llm.agenerate([messages])
            return response.generations[0][0].text.strip()
        
        except Exception as e:
            print(f"❌ Error generating clarification question: {e}")
            return "Could you tell me more about what kind of movies you enjoy?"
    
    async def trace_conversation(self, session_id: str, input_text: str, output_text: str, metadata: Dict[str, Any] = None):
        """Trace conversation with LangSmith."""
        try:
            if self.langsmith_client:
                # Create a run for this conversation
                run = self.langsmith_client.create_run(
                    name=f"movie_recommendation_{session_id}",
                    run_type="chain",
                    inputs={"user_message": input_text},
                    outputs={"bot_response": output_text},
                    metadata={
                        "session_id": session_id,
                        "timestamp": datetime.utcnow().isoformat(),
                        **(metadata or {})
                    }
                )
                
                if run and hasattr(run, 'id'):
                    print(f"✅ Traced conversation for session {session_id} - Run ID: {run.id}")
                    return run.id
                else:
                    print(f"⚠️ LangSmith run created but no ID returned for session {session_id}")
                    return None
            else:
                print("⚠️ LangSmith tracing not available")
                return None
        
        except Exception as e:
            print(f"❌ Error tracing conversation: {e}")
            return None

    async def trace_parameter_extraction(self, session_id: str, message: str, extracted_data: Dict[str, Any], conversation_history: List[Message] = None):
        """Trace parameter extraction step."""
        try:
            if self.langsmith_client:
                run = self.langsmith_client.create_run(
                    name=f"parameter_extraction_{session_id}",
                    run_type="tool",
                    inputs={
                        "user_message": message,
                        "conversation_history_length": len(conversation_history) if conversation_history else 0
                    },
                    outputs={"extracted_data": extracted_data},
                    metadata={
                        "session_id": session_id,
                        "step": "parameter_extraction",
                        "timestamp": datetime.utcnow().isoformat()
                    }
                )
                if run and hasattr(run, 'id'):
                    print(f"✅ Traced parameter extraction for session {session_id} - Run ID: {run.id}")
                    return run.id
                else:
                    print(f"⚠️ LangSmith run created but no ID returned for parameter extraction {session_id}")
                    return None
            else:
                print("⚠️ LangSmith tracing not available")
                return None
        except Exception as e:
            print(f"❌ Error tracing parameter extraction: {e}")
            return None

    async def trace_llm_call(self, session_id: str, step_name: str, inputs: Dict[str, Any], outputs: Dict[str, Any], metadata: Dict[str, Any] = None):
        """Trace individual LLM calls."""
        try:
            if self.langsmith_client:
                run = self.langsmith_client.create_run(
                    name=f"{step_name}_{session_id}",
                    run_type="llm",
                    inputs=inputs,
                    outputs=outputs,
                    metadata={
                        "session_id": session_id,
                        "step": step_name,
                        "timestamp": datetime.utcnow().isoformat(),
                        **(metadata or {})
                    }
                )
                if run and hasattr(run, 'id'):
                    print(f"✅ Traced {step_name} for session {session_id} - Run ID: {run.id}")
                    return run.id
                else:
                    print(f"⚠️ LangSmith run created but no ID returned for {step_name} {session_id}")
                    return None
            else:
                print("⚠️ LangSmith tracing not available")
                return None
        except Exception as e:
            print(f"❌ Error tracing {step_name}: {e}")
            return None

    async def trace_movie_search(self, session_id: str, preferences: Dict[str, Any], movies_found: List[Any], metadata: Dict[str, Any] = None):
        """Trace movie search step."""
        try:
            if self.langsmith_client:
                run = self.langsmith_client.create_run(
                    name=f"movie_search_{session_id}",
                    run_type="tool",
                    inputs={"preferences": preferences},
                    outputs={
                        "movies_found": len(movies_found),
                        "movie_titles": [m.title for m in movies_found[:5]] if movies_found else []
                    },
                    metadata={
                        "session_id": session_id,
                        "step": "movie_search",
                        "timestamp": datetime.utcnow().isoformat(),
                        **(metadata or {})
                    }
                )
                if run and hasattr(run, 'id'):
                    print(f"✅ Traced movie search for session {session_id} - Run ID: {run.id}")
                    return run.id
                else:
                    print(f"⚠️ LangSmith run created but no ID returned for movie search {session_id}")
                    return None
            else:
                print("⚠️ LangSmith tracing not available")
                return None
        except Exception as e:
            print(f"❌ Error tracing movie search: {e}")
            return None
    
    async def process_feedback(self, feedback_text: str, movie: Any = None, recommended_movies: List[Any] = None) -> Dict[str, Any]:
        """Process user feedback about a movie."""
        try:
            system_prompt = """
            You are a movie feedback analyzer. Extract movie information, sentiment, and preferences from user feedback.
            
            IMPORTANT: Look for movie titles in the feedback text. Common patterns:
            - "I liked [Movie Name]"
            - "I hated [Movie Name]"
            - "[Movie Name] was great"
            - "I watched [Movie Name]"
            - "[Movie Name] movie"
            
            If recommended movies are provided, prioritize matching against those movies first.
            If no exact match is found in recommended movies, then look for general movie titles.
            
            Return ONLY a valid JSON object with this exact structure:
            {
                "sentiment": "positive|negative|neutral",
                "rating": 1-5,
                "preferences_learned": ["action", "thriller"],
                "feedback_type": "like|dislike|neutral",
                "movie_mentioned": "exact movie title or null",
                "confidence": 0.0-1.0
            }
            
            Examples:
            - "I liked perfect blue movie" → {"sentiment": "positive", "rating": 4, "preferences_learned": [], "feedback_type": "like", "movie_mentioned": "Perfect Blue", "confidence": 0.9}
            - "I hated Mission Impossible" → {"sentiment": "negative", "rating": 2, "preferences_learned": [], "feedback_type": "dislike", "movie_mentioned": "Mission: Impossible", "confidence": 0.9}
            - "Batman was amazing" → {"sentiment": "positive", "rating": 5, "preferences_learned": ["action"], "feedback_type": "like", "movie_mentioned": "Batman", "confidence": 0.8}
            - "I love action movies" → {"sentiment": "positive", "rating": 4, "preferences_learned": ["action"], "feedback_type": "like", "movie_mentioned": null, "confidence": 0.7}
            
            Return ONLY the JSON object, no additional text.
            """
            
            # Build context with recommended movies if available
            context_parts = [f"User feedback: {feedback_text}"]
            
            if movie:
                context_parts.append(f"Known movie: {movie.title}")
            
            if recommended_movies:
                recommended_titles = [m.title for m in recommended_movies]
                context_parts.append(f"Recommended movies in this session: {', '.join(recommended_titles)}")
                context_parts.append("IMPORTANT: Try to match the feedback against these recommended movies first.")
            
            context_prompt = "\n".join(context_parts)
            
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=context_prompt)
            ]
            
            response = await self.llm.agenerate([messages])
            response_text = response.generations[0][0].text.strip()
            
            print(f"🔍 LLM Feedback Response: {response_text}")
            
            try:
                # Try to extract JSON from the response if it's wrapped in other text
                if response_text.startswith('```json'):
                    response_text = response_text[7:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                
                result = json.loads(response_text)
                print(f"✅ Parsed feedback: {result}")
                return result
            except json.JSONDecodeError as e:
                print(f"❌ JSON parsing failed: {e}")
                print(f"❌ Raw response: {response_text}")
                
                # Try to extract movie name using fallback method with recommended movies context
                movie_mentioned = self._extract_movie_name_fallback(feedback_text, recommended_movies)
                if movie_mentioned:
                    return {
                        "sentiment": "positive" if any(word in feedback_text.lower() for word in ["like", "love", "enjoy", "great", "amazing"]) else "negative" if any(word in feedback_text.lower() for word in ["hate", "dislike", "terrible", "bad"]) else "neutral",
                        "rating": 4 if "like" in feedback_text.lower() or "love" in feedback_text.lower() else 2 if "hate" in feedback_text.lower() or "dislike" in feedback_text.lower() else 3,
                        "preferences_learned": [],
                        "feedback_type": "like" if "like" in feedback_text.lower() or "love" in feedback_text.lower() else "dislike" if "hate" in feedback_text.lower() or "dislike" in feedback_text.lower() else "neutral",
                        "movie_mentioned": movie_mentioned,
                        "confidence": 0.7
                    }
                
                return {
                    "sentiment": "neutral",
                    "rating": 3,
                    "preferences_learned": [],
                    "feedback_type": "neutral",
                    "movie_mentioned": None,
                    "confidence": 0.5
                }
        
        except Exception as e:
            print(f"❌ Error processing feedback: {e}")
            return {
                "sentiment": "neutral",
                "rating": 3,
                "preferences_learned": [],
                "feedback_type": "neutral",
                "movie_mentioned": None,
                "confidence": 0.5
            }


# Global LLM service instance
llm_service = LLMService()

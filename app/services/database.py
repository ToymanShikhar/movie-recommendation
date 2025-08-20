"""
Database service for MongoDB operations.
"""
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo.errors import DuplicateKeyError, ConnectionFailure
from bson import ObjectId

from app.config import settings
from app.models.user import UserSession, Message, Movie, Feedback, UserPreferences, User


class DatabaseService:
    """Service for handling MongoDB operations."""
    
    def __init__(self):
        self.client: Optional[AsyncIOMotorClient] = None
        self.db = None
        self.sessions_collection = None
        self.users_collection = None
    
    async def connect(self):
        """Connect to MongoDB."""
        try:
            self.client = AsyncIOMotorClient(settings.mongodb_uri)
            self.db = self.client.movie_chatbot
            self.sessions_collection = self.db.sessions
            self.users_collection = self.db.users
            
            # Create indexes
            await self.sessions_collection.create_index("session_id", unique=True)
            await self.sessions_collection.create_index("created_at", expireAfterSeconds=settings.session_timeout)
            await self.sessions_collection.create_index("user_id")
            await self.users_collection.create_index("user_id", unique=True)
            
            print("✅ Connected to MongoDB")
        except Exception as e:
            print(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    async def disconnect(self):
        """Disconnect from MongoDB."""
        if self.client:
            self.client.close()
            print("✅ Disconnected from MongoDB")
    
    async def get_session(self, session_id: str) -> Optional[UserSession]:
        """Get user session by session ID."""
        try:
            session_data = await self.sessions_collection.find_one({"session_id": session_id})
            if session_data:
                # Convert ObjectId to string for proper validation
                if "_id" in session_data and session_data["_id"]:
                    session_data["_id"] = str(session_data["_id"])
                return UserSession(**session_data)
            return None
        except Exception as e:
            print(f"❌ Error getting session {session_id}: {e}")
            return None
    
    async def create_session(self, session_id: str, user_id: str) -> UserSession:
        """Create a new user session."""
        try:
            # Ensure user exists
            user = await self.get_user(user_id)
            if not user:
                print(f"🔍 User {user_id} not found, creating new user")
                user = await self.create_user(user_id)
                if not user:
                    raise Exception(f"Failed to create user {user_id}")
            
            # Update user's session count and last session time
            await self.update_user(user_id, 
                                 total_sessions=user.total_sessions + 1,
                                 last_session_at=datetime.utcnow())
            
            session = UserSession(
                session_id=session_id,
                user_id=user_id,
                created_at=datetime.utcnow(),
                last_updated=datetime.utcnow()
            )
            
            session_dict = session.model_dump(by_alias=True)
            await self.sessions_collection.insert_one(session_dict)
            print(f"✅ Created session {session_id} for user {user_id}")
            return session
        except DuplicateKeyError:
            # Session already exists, return existing
            return await self.get_session(session_id)
        except Exception as e:
            print(f"❌ Error creating session {session_id}: {e}")
            raise
    
    async def update_session(self, session_id: str, **updates) -> bool:
        """Update session data."""
        try:
            updates["last_updated"] = datetime.utcnow()
            result = await self.sessions_collection.update_one(
                {"session_id": session_id},
                {"$set": updates}
            )
            return result.modified_count > 0
        except Exception as e:
            print(f"❌ Error updating session {session_id}: {e}")
            return False
    
    async def add_message_to_session(self, session_id: str, message: Message) -> bool:
        """Add a message to session conversation history."""
        try:
            # Limit conversation history
            await self.sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$push": {
                        "conversation_history": {
                            "$each": [message.model_dump()],
                            "$slice": -settings.max_conversation_history
                        }
                    },
                    "$set": {"last_updated": datetime.utcnow()}
                }
            )
            return True
        except Exception as e:
            print(f"❌ Error adding message to session {session_id}: {e}")
            return False
    
    async def add_recommendation_to_session(self, session_id: str, movie: Movie) -> bool:
        """Add a movie recommendation to session history."""
        try:
            await self.sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$push": {
                        "recommendation_history": {
                            "$each": [movie.model_dump()],
                            "$slice": -20  # Keep last 20 recommendations
                        }
                    },
                    "$set": {"last_updated": datetime.utcnow()}
                }
            )
            return True
        except Exception as e:
            print(f"❌ Error adding recommendation to session {session_id}: {e}")
            return False
    
    async def update_preferences(self, session_id: str, preferences: UserPreferences) -> bool:
        """Update user preferences."""
        try:
            await self.update_session(session_id, preferences=preferences.dict())
            print(f"✅ Updated preferences for session {session_id}")
            return True
        except Exception as e:
            print(f"❌ Error updating preferences for session {session_id}: {e}")
            return False

    # User operations
    async def create_user(self, user_id: str, username: Optional[str] = None, email: Optional[str] = None) -> Optional[User]:
        """Create a new user."""
        try:
            user = User(
                user_id=user_id,
                username=username,
                email=email,
                created_at=datetime.utcnow(),
                last_updated=datetime.utcnow()
            )
            
            user_dict = user.model_dump(by_alias=True)
            await self.users_collection.insert_one(user_dict)
            print(f"✅ Created user {user_id}")
            return user
        except DuplicateKeyError:
            # User already exists, return existing
            return await self.get_user(user_id)
        except Exception as e:
            print(f"❌ Error creating user {user_id}: {e}")
            return None
    
    async def get_user(self, user_id: str) -> Optional[User]:
        """Get user by user_id."""
        try:
            user_data = await self.users_collection.find_one({"user_id": user_id})
            if user_data:
                # Convert ObjectId to string for proper validation
                if "_id" in user_data and user_data["_id"]:
                    user_data["_id"] = str(user_data["_id"])
                return User(**user_data)
            return None
        except Exception as e:
            print(f"❌ Error getting user {user_id}: {e}")
            return None
    
    async def update_user(self, user_id: str, **updates) -> bool:
        """Update user data."""
        try:
            updates["last_updated"] = datetime.utcnow()
            result = await self.users_collection.update_one(
                {"user_id": user_id},
                {"$set": updates}
            )
            return result.modified_count > 0
        except Exception as e:
            print(f"❌ Error updating user {user_id}: {e}")
            return False
    
    async def get_user_favorites(self, user_id: str) -> List[Movie]:
        """Get user's favorite movies."""
        try:
            print(f"🔍 Getting favorites for user: {user_id}")
            user = await self.get_user(user_id)
            if user:
                print(f"🔍 Found {len(user.favorites)} favorites for user")
                for i, movie in enumerate(user.favorites):
                    print(f"  {i+1}. {movie.title} (ID: {movie.id})")
                return user.favorites
            else:
                print(f"❌ User {user_id} not found")
                return []
        except Exception as e:
            print(f"❌ Error getting favorites for user {user_id}: {e}")
            return []
    
    async def add_user_favorite(self, user_id: str, movie: Movie) -> bool:
        """Add a movie to user's favorites."""
        try:
            print(f"🔍 Adding favorite for user: {user_id}, movie: {movie.title} (ID: {movie.id})")
            
            # Check if movie is already in favorites
            user = await self.get_user(user_id)
            if user:
                existing_favorites = [f.id for f in user.favorites]
                print(f"🔍 Existing favorites: {existing_favorites}")
                
                if movie.id not in existing_favorites:
                    # Use MongoDB push operation to add to favorites array
                    result = await self.users_collection.update_one(
                        {"user_id": user_id},
                        {
                            "$push": {"favorites": movie.model_dump()},
                            "$set": {"last_updated": datetime.utcnow()}
                        }
                    )
                    
                    if result.modified_count > 0:
                        print(f"✅ Added movie {movie.title} to favorites for user {user_id}")
                        return True
                    else:
                        print(f"⚠️ Failed to add movie {movie.title} to favorites")
                        return False
                else:
                    print(f"⚠️ Movie {movie.title} already in favorites for user {user_id}")
                    return False
            else:
                print(f"❌ User {user_id} not found")
                return False
        except Exception as e:
            print(f"❌ Error adding favorite for user {user_id}: {e}")
            return False
    
    async def remove_user_favorite(self, user_id: str, movie_id: int) -> bool:
        """Remove a movie from user's favorites."""
        try:
            print(f"🔍 Removing favorite for user: {user_id}, movie_id: {movie_id}")
            
            user = await self.get_user(user_id)
            if user:
                # Use MongoDB pull operation to remove from favorites array
                result = await self.users_collection.update_one(
                    {"user_id": user_id},
                    {
                        "$pull": {"favorites": {"id": movie_id}},
                        "$set": {"last_updated": datetime.utcnow()}
                    }
                )
                
                if result.modified_count > 0:
                    print(f"✅ Removed movie {movie_id} from favorites for user {user_id}")
                    return True
                else:
                    print(f"⚠️ Movie {movie_id} not found in favorites for user {user_id}")
                    return False
            else:
                print(f"❌ User {user_id} not found")
                return False
        except Exception as e:
            print(f"❌ Error removing favorite for user {user_id}: {e}")
            return False
    
    async def save_user_feedback(self, user_id: str, feedback: Feedback) -> bool:
        """Save user feedback to user profile."""
        try:
            print(f"🔍 Saving feedback for user: {user_id}, movie: {feedback.movie_id}")
            
            # Check if feedback already exists for this movie
            user = await self.get_user(user_id)
            if user:
                existing_feedback = [f for f in user.feedback if f.movie_id == feedback.movie_id]
                if existing_feedback:
                    # Update existing feedback
                    result = await self.users_collection.update_one(
                        {"user_id": user_id, "feedback.movie_id": feedback.movie_id},
                        {
                            "$set": {
                                "feedback.$.rating": feedback.rating,
                                "feedback.$.feedback_type": feedback.feedback_type,
                                "feedback.$.comment": feedback.comment,
                                "feedback.$.timestamp": feedback.timestamp,
                                "last_updated": datetime.utcnow()
                            }
                        }
                    )
                else:
                    # Add new feedback
                    result = await self.users_collection.update_one(
                        {"user_id": user_id},
                        {
                            "$push": {"feedback": feedback.model_dump()},
                            "$set": {"last_updated": datetime.utcnow()}
                        }
                    )
                
                if result.modified_count > 0:
                    print(f"✅ Saved feedback for user {user_id}")
                    return True
                else:
                    print(f"⚠️ Failed to save feedback for user {user_id}")
                    return False
            else:
                print(f"❌ User {user_id} not found")
                return False
        except Exception as e:
            print(f"❌ Error saving feedback for user {user_id}: {e}")
            return False
    
    async def get_user_feedback(self, user_id: str) -> List[Feedback]:
        """Get user feedback for recommendation purposes."""
        try:
            print(f"🔍 Getting feedback for user: {user_id}")
            
            user = await self.get_user(user_id)
            if user:
                feedback_list = user.feedback if user.feedback else []
                print(f"✅ Retrieved {len(feedback_list)} feedback items for user {user_id}")
                return feedback_list
            else:
                print(f"❌ User {user_id} not found")
                return []
        except Exception as e:
            print(f"❌ Error getting feedback for user {user_id}: {e}")
            return []


# Global database service instance
database_service = DatabaseService()

# 🎬 Intelligent Movie Recommendation Chatbot
This advanced chatbot delivers highly personalized movie recommendations through sophisticated natural language conversations. Powered by Google Gemini 2.0-flash and orchestrated with LangGraph, it intelligently understands complex user preferences, maintains context across conversations, and provides precisely targeted movie suggestions from TMDb API. The system features a cutting-edge responsive UI, comprehensive user management, and AI-enhanced recommendation algorithms that learn from user feedback, all orchestrated through intelligent workflow management.

## 🏗️ Architecture

### Advanced Architecture Components
- **FastAPI Server**: High-performance async REST API with comprehensive middleware and error handling
- **LangGraph Workflow Orchestration**: Intelligent conversation flow management with state-based routing
- **Google Gemini 2.0-flash**: Cutting-edge conversational AI with advanced context understanding
- **Advanced TMDb Integration**: Dual API authentication (v3/v4) with fuzzy search and intelligent caching
- **MongoDB with Optimization**: Indexed database with TTL management and intelligent data separation
- **Sophisticated State Management**: User/session data separation with persistent cross-session learning
- **Modern Progressive Web UI**: Responsive interface with advanced animations and real-time interactions
- **LangSmith Integration**: Comprehensive observability with multi-step conversation tracing

### 🚀 Advanced Features
- ✅ **AI-Powered Conversations**: Google Gemini 2.0-flash with full context awareness
- ✅ **LangGraph Workflow Orchestration**: Intelligent conversation routing and state management
- ✅ **Intelligent Recommendation Engine**: Machine learning-style algorithms with multi-criteria scoring
- ✅ **Advanced User Management**: Persistent user profiles with cross-session data continuity
- ✅ **Sophisticated Feedback Learning**: Jaccard similarity scoring with preference adaptation
- ✅ **Fuzzy Movie Search**: Advanced movie name matching with typo tolerance
- ✅ **Comprehensive Observability**: LangSmith tracing with detailed flow monitoring
- ✅ **Modern Progressive UI**: Responsive design with advanced animations and interactions
- ✅ **Intelligent Data Separation**: User-specific vs session-specific data optimization
- ✅ **Mood-Based Recommendations**: Emotional context understanding for better suggestions
- ✅ **Real-time Feedback Processing**: Instant preference learning from user interactions
- ✅ **Advanced Error Handling**: Graceful degradation with intelligent fallback mechanisms
## 🚀 Quick Start

### Prerequisites
- **Python 3.8+** (recommended: Python 3.11+)
- **MongoDB** (local installation or Docker)
- **Google Gemini API Key** (primary LLM provider)
- **TMDb API Key or Read Access Token** (movie data)
- **LangSmith API Key** (optional, for observability)

### Installation

#### 1. **Automated Setup**
```bash
# Run the setup script
python setup.py
```

#### 2. **Environment Configuration**
```bash
# Edit .env file with your API keys
# LLM Configuration
GEMINI_API_KEY=your_gemini_api_key_here

# TMDb Configuration
TMDB_READ_ACCESS_TOKEN=your_tmdb_read_access_token_here
TMDB_API_KEY=your_tmdb_api_key_here

# Database Configuration
MONGODB_URI=mongodb://localhost:27017/movie_chatbot

# LangSmith Configuration (Optional)
LANGSMITH_API_KEY=your_langsmith_api_key_here

# Application Configuration
APP_NAME=Movie Recommendation Chatbot
APP_VERSION=1.0.0
DEBUG=True
LOG_LEVEL=INFO

# Feature Flags
ENABLE_LANGSMITH=True
ENABLE_FEEDBACK_LOOP=True
ENABLE_CACHING=True # Caching not used anywhere

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
CORS_ORIGINS=["http://localhost:3000", "http://localhost:8000"]

# Session Configuration
SESSION_TIMEOUT=3600  # 1 hour in seconds
MAX_CONVERSATION_HISTORY=50
```

3. **Start MongoDB**
```bash
# Install MongoDB locally
# Follow the official MongoDB installation guide for your OS
```

4. **Run the Application**
```bash
# Activate virtual environment first
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate     # On Windows

# Then start the application
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```



### 🌐 Access the Application
- **🤖 Chatbot Interface**: http://localhost:8000/chat-interface (main chat UI)
- **📚 API Documentation**: http://localhost:8000/docs (interactive Swagger UI)
- **📖 Alternative Docs**: http://localhost:8000/redoc (ReDoc format)
- **💚 Health Check**: http://localhost:8000/health (service status)
- **ℹ️ API Info**: http://localhost:8000/info (configuration details)


## 📁 Project Structure
```
project-questt/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Configuration management
│   ├── models/                 # Data models
│   │   ├── __init__.py
│   │   └── user.py            # User, session, and movie models
│   ├── services/               # Business logic
│   │   ├── __init__.py
│   │   ├── chatbot_agent.py   # LangGraph-powered chatbot orchestration
│   │   ├── tmdb_service.py    # TMDb API integration
│   │   ├── database.py        # MongoDB operations
│   │   └── llm_service.py     # LLM integration
│   ├── api/                   # API routes
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   └── favorites.py
│   └── static/                # Frontend assets
│       └── index.html         # Modern chat interface
├── requirements.txt
├── .env
├── setup.py
└── README.md
```

## 🔌 API Endpoints

### 🤖 Core Chat Endpoints
- **`POST /chat`** - Advanced chatbot interaction with context awareness
- **`POST /set_user_id`** - Set and validate user ID with session management
- **`GET /`** - Root endpoint with API navigation
- **`GET /chat-interface`** - Serve the modern chat UI

### ❤️ Favorites Management
- **`GET /favorites/{session_id}`** - Retrieve user favorites with metadata
- **`POST /favorites/{session_id}/{movie_id}`** - Add movie to favorites
- **`DELETE /favorites/{session_id}/{movie_id}`** - Remove from favorites

### 🔧 Utility Endpoints
- **`GET /health`** - Comprehensive health check with service status
- **`GET /info`** - Application info with feature flags and configuration
- **`GET /docs`** - Interactive Swagger API documentation
- **`GET /redoc`** - Alternative ReDoc API documentation

### 📁 Static Assets
- **`/static/*`** - Static file serving for CSS, JS, and assets

## 💬 Advanced Conversation Examples

### 🎬 Basic Movie Request
```
User: "Suggest action thrillers for a weekend"

Bot: "Okay, I see you're in the mood for some action-packed thrillers! Based on your preferences, I've got a few recommendations for you. How about "xXx" from 2002? It's a classic action-thriller with plenty of stunts and excitement. Or, if you're looking for something more recent, "Ballerina" (2025) and "A Working Man" (2025) might be right up your alley.
I've also included "Mission: Impossible - The Final Reckoning" (2025) and "Phantom" (2023) on the list.
Do any of these titles sound interesting to you? Or would you like me to provide some more options based on specific actors or themes you enjoy?"

User: "I love to watch tom cruise"

Bot: "Okay, based on your love for thrillers and action movies starring Tom Cruise, I've got some recommendations for you!
1. Mission: Impossible (1996) - A classic that started it all! You get Cruise as Ethan Hunt in a high-stakes spy thriller.
2. Mission: Impossible III (2006) - More intense action and thrilling set pieces. Definitely worth watching if you enjoy the series.
3. Minority Report (2002) - A sci-fi thriller directed by Steven Spielberg, where Cruise is trying to prevent crimes before they happen. Super engaging!
4. Mission: Impossible II (2000) - Another dose of Ethan Hunt's adventures, packed with action and suspense.
5. War of the Worlds (2005) - Cruise battles aliens in this thrilling and visually stunning Spielberg adaptation.
How do these sound? Would you like more recommendations based on any of these, or perhaps something a bit different?"
```

### 🧠 Advanced Feedback Learning
```
User: "I had watched minority report and absolutely loved it"

Bot: "Thank you for your feedback about 'Minority Report'! I'll use this to provide better recommendations in the future."
```


## 📊 Advanced Observability with LangSmith

The application features enterprise-grade observability with comprehensive LangSmith integration for monitoring, debugging, and optimizing the AI conversation flows.

### 🔍 Example Complete Flow

When a user asks "I want action movies with Tom Cruise", you'll see this complete flow in LangSmith:

#### Step 1: Parameter Extraction
```json
{
  "name": "parameter_extraction_session_20241208_143022_123456",
  "run_type": "tool",
  "inputs": {
    "user_message": "I want action movies with Tom Cruise",
    "conversation_history_length": 2
  },
  "outputs": {
    "extracted_data": {
      "intent": "movie_request",
      "confidence": 0.95,
      "entities": {
        "genres": ["action"],
        "actors": ["Tom Cruise"]
      }
    }
  }
}
```

#### Step 2: LLM Call
```json
{
  "name": "parameter_extraction_llm_session_20241208_143022_123456",
  "run_type": "llm",
  "inputs": {
    "system_prompt": "You are a movie recommendation assistant...",
    "user_message": "I want action movies with Tom Cruise",
    "conversation_history_length": 2
  },
  "outputs": {
    "extracted_data": {
      "intent": "movie_request",
      "confidence": 0.95,
      "entities": {
        "genres": ["action"],
        "actors": ["Tom Cruise"]
      }
    },
    "raw_response": "{\"intent\": \"movie_request\", ...}"
  }
}
```

#### Step 3: Movie Search
```json
{
  "name": "movie_search_session_20241208_143022_123456",
  "run_type": "tool",
  "inputs": {
    "preferences": {
      "genres": ["action"],
      "actors": ["Tom Cruise"],
      "rating_range": [7.0, 10.0]
    }
  },
  "outputs": {
    "movies_found": 5,
    "movie_titles": ["Mission: Impossible", "Top Gun: Maverick", ...]
  },
  "metadata": {
    "user_id": "user_123",
    "already_recommended_count": 0,
    "user_feedback_count": 2,
    "search_criteria": {
      "genres": ["action"],
      "actors": ["Tom Cruise"]
    }
  }
}
```

#### Step 4: Main Conversation
```json
{
  "name": "movie_recommendation_session_20241208_143022_123456",
  "run_type": "chain",
  "inputs": {
    "user_message": "I want action movies with Tom Cruise"
  },
  "outputs": {
    "bot_response": "Great choice! Tom Cruise has some amazing action films..."
  },
  "metadata": {
    "session_id": "session_20241208_143022_123456",
    "user_id": "user_123",
    "intent": "movie_request",
    "confidence": 0.95,
    "requires_clarification": false,
    "extracted_entities": {
      "genres": ["action"],
      "actors": ["Tom Cruise"]
    },
    "processing_steps": [
      "parameter_extraction",
      "intent_detection", 
      "response_generation"
    ]
  }
}
```

### 🤖 AI-Powered Recommendation Engine with LangGraph Orchestration
- **🧠 LangGraph Workflow Management**: Intelligent conversation flow orchestration with state-based routing
- **🧠 Context-Aware Collection**: Full conversation history for parameter extraction
- **📊 Machine Learning Integration**: Feedback-driven preference adaptation
- **🎯 Jaccard Similarity Scoring**: Multi-attribute movie matching algorithms
- **🚫 Intelligent Duplicate Prevention**: Avoids repetitive recommendations
- **🎭 Mood-Based Suggestions**: Emotional context understanding
- **🔍 Fuzzy Search Capabilities**: Typo-tolerant movie name matching
- **🔄 Workflow State Management**: Persistent conversation state with intelligent routing

## 🏗️ Technical Architecture

### 🏢 System Design
- **🔧 Service Layer Pattern**: Clean separation of concerns with dependency injection
- **📊 Repository Pattern**: Optimized MongoDB operations
- **🎭 State Management**: User/session data separation with TTL optimization
- **🔄 Async Operations**: Non-blocking I/O throughout the application stack
- **📈 Scalability Ready**: Horizontal scaling support with stateless design
- **🔄 LangGraph Workflow Orchestration**: Intelligent conversation flow management with state persistence

### 🛠️ Technology Stack
- **🐍 Backend**: Python 3.11+ with FastAPI and Pydantic v2
- **🧠 AI/ML**: Google Gemini 2.0-flash with advanced prompt engineering
- **🔄 Workflow Orchestration**: LangGraph for intelligent conversation flow management
- **🗄️ Database**: MongoDB with Motor (async)
- **🎨 Frontend**: Progressive Web App with modern CSS and JavaScript
- **📊 Observability**: LangSmith integration with comprehensive tracing
- **🚀 Deployment**: Production-ready with optimized performance



---

**🎬 Built with ❤️ for movie enthusiasts who want intelligent, personalized recommendations through natural conversation.**

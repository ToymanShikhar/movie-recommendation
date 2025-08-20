"""
TMDb service for movie data and recommendations.
"""
import httpx
from typing import List, Optional, Dict, Any
from datetime import datetime

from app.config import settings
from app.models.user import Movie, UserPreferences


class TMDBService:
    """Service for handling TMDb API operations."""
    
    def __init__(self):
        self.api_key = settings.tmdb_api_key
        self.read_access_token = settings.tmdb_read_access_token
        self.base_url = "https://api.themoviedb.org/3"
        self.image_base_url = "https://image.tmdb.org/t/p"
        # Configure httpx client with SSL verification disabled to handle SSL issues
        self.client = httpx.AsyncClient(
            timeout=30.0,
            verify=False,
            follow_redirects=True
        )
        self.genre_map = {}  # Cache for genre ID to name mapping
        
        # Debug: Print authentication method
        if self.read_access_token:
            print(f"🔐 TMDb: Using Read Access Token (v4 auth) - Token: {self.read_access_token[:10]}...")
        elif self.api_key:
            print(f"🔑 TMDb: Using API Key - Key: {self.api_key[:10]}...")
        else:
            raise ValueError("Either TMDB_API_KEY or TMDB_READ_ACCESS_TOKEN must be provided")
        
        print(f"🌐 TMDb: Base URL: {self.base_url}")
    
    async def close(self):
        """Close the HTTP client."""
        await self.client.aclose()
    
    async def _load_genre_map(self):
        """Load and cache genre ID to name mapping."""
        if not self.genre_map:
            print(f"🎭 TMDb: Loading genre map...")
            try:
                url = self._build_url("/genre/movie/list")
                headers = self._get_headers()
                response = await self.client.get(url, headers=headers)
                response.raise_for_status()
                
                data = response.json()
                self.genre_map = {genre["id"]: genre["name"] for genre in data.get("genres", [])}
                print(f"✅ TMDb: Loaded {len(self.genre_map)} genres into cache")
            except Exception as e:
                print(f"❌ TMDb: Error loading genre map: {e}")
                self.genre_map = {}
    
    def _build_url(self, endpoint: str) -> str:
        """Build TMDb API URL."""
        if self.read_access_token:
            # Use Read Access Token
            url = f"{self.base_url}{endpoint}"
            print(f"🔗 TMDb: Built URL: {url}")
            return url
        else:
            # Use API Key
            url = f"{self.base_url}{endpoint}?api_key={self.api_key[:10]}..."
            print(f"🔗 TMDb: Built URL: {url}")
            return f"{self.base_url}{endpoint}?api_key={self.api_key}"
    
    def _get_headers(self) -> Dict[str, str]:
        """Get headers for TMDb API requests."""
        if self.read_access_token:
            headers = {"Authorization": f"Bearer {self.read_access_token}"}
            print(f"🔐 TMDb: Using Bearer token auth")
            return headers
        else:
            print(f"🔑 TMDb: Using API key auth (no headers)")
            return {}
    
    def _get_image_url(self, path: str, size: str = "w500") -> str:
        """Get image URL from TMDb."""
        if not path:
            return ""
        return f"{self.image_base_url}/{size}{path}"
    
    def _get_mood_genres(self, mood: str) -> List[str]:
        """Map mood to appropriate genres."""
        mood_to_genres = {
            "excited": ["action", "thriller", "adventure"],
            "relaxed": ["drama", "romance", "family"],
            "happy": ["comedy", "family", "animation"],
            "romantic": ["romance", "drama"],
            "adventurous": ["adventure", "action", "fantasy"],
            "funny": ["comedy", "family"],
            "scary": ["horror", "thriller"],
            "sad": ["drama", "romance"],
            "mysterious": ["mystery", "thriller", "crime"],
            "epic": ["adventure", "fantasy", "action"],
            "nostalgic": ["drama", "family"],
            "energetic": ["action", "adventure", "comedy"],
            "contemplative": ["drama", "documentary"],
            "uplifting": ["family", "comedy", "drama"]
        }
        
        if mood and mood.lower() in mood_to_genres:
            genres = mood_to_genres[mood.lower()]
            print(f"🎭 TMDb: Mapped mood '{mood}' to genres: {genres}")
            return genres
        return []
    
    async def search_movies(self, query: str, filters: Optional[Dict[str, Any]] = None) -> List[Movie]:
        """Search movies with optional filters."""
        print(f"🔍 TMDb: Searching movies for query: '{query}'")
        try:
            params = {"query": query, "language": "en-US", "page": 1}
            if filters:
                params.update(filters)
                print(f"🔍 TMDb: Applied filters: {filters}")
            
            url = self._build_url("/search/movie")
            headers = self._get_headers()
            print(f"🔍 TMDb: Making request to: {url}")
            print(f"🔍 TMDb: Params: {params}")
            
            response = await self.client.get(url, params=params, headers=headers)
            
            response.raise_for_status()
            
            data = response.json()
            print(f"🔍 TMDb: Found {len(data.get('results', []))} results")
            
            movies = []
            for movie_data in data.get("results", [])[:10]:  # Limit to 10 results
                movie = await self._parse_movie_data(movie_data)
                if movie:
                    movies.append(movie)
                    print(f"🎬 TMDb: Parsed movie: {movie.title}")
            
            print(f"✅ TMDb: Successfully returned {len(movies)} movies")
            return movies
        except Exception as e:
            print(f"❌ TMDb: Error searching movies: {e}")
            return []
    
    async def fuzzy_search_movies(self, query: str, threshold: float = 0.6) -> List[Movie]:
        """Search movies with fuzzy matching for misspelled names."""
        print(f"🔍 TMDb: Fuzzy searching movies for query: '{query}'")
        try:
            # First, try exact search
            exact_results = await self.search_movies(query)
            
            if exact_results:
                print(f"🔍 TMDb: Found {len(exact_results)} exact matches")
                return exact_results
            
            # If no exact matches, try fuzzy search with variations
            import difflib
            
            # Common misspellings and variations
            variations = [
                query,
                query.replace(" ", ""),  # Remove spaces
                query.lower(),
                query.title(),
                query.replace("the", "").strip(),  # Remove "the"
                query.replace("movie", "").strip(),  # Remove "movie"
                query.replace("film", "").strip(),  # Remove "film"
            ]
            
            all_results = []
            seen_ids = set()
            
            for variation in variations:
                if len(variation) < 2:  # Skip very short variations
                    continue
                    
                results = await self.search_movies(variation)
                for movie in results:
                    if movie.id not in seen_ids:
                        # Calculate similarity score
                        similarity = difflib.SequenceMatcher(None, query.lower(), movie.title.lower()).ratio()
                        if similarity >= threshold:
                            movie.similarity_score = similarity  # Add similarity score
                            all_results.append(movie)
                            seen_ids.add(movie.id)
            
            # Sort by similarity score
            all_results.sort(key=lambda x: getattr(x, 'similarity_score', 0), reverse=True)
            
            print(f"🔍 TMDb: Found {len(all_results)} fuzzy matches")
            return all_results[:5]  # Return top 5 matches
            
        except Exception as e:
            print(f"❌ TMDb: Error in fuzzy search: {e}")
            return []
    
    async def get_popular_movies(self, genre: Optional[str] = None, limit: int = 10, exclude_movie_ids: List[int] = None) -> List[Movie]:
        """Get popular movies, optionally filtered by genre and excluding already recommended movies."""
        if exclude_movie_ids is None:
            exclude_movie_ids = []
            
        print(f"🎯 TMDb: Getting popular movies (genre: {genre}, limit: {limit}, excluding: {len(exclude_movie_ids)} movies)")
        try:
            url = self._build_url("/movie/popular")
            params = {"language": "en-US", "page": 1}
            headers = self._get_headers()
            response = await self.client.get(url, params=params, headers=headers)
            response.raise_for_status()
            
            data = response.json()
            movies = []
            
            for movie_data in data.get("results", [])[:limit * 2]:  # Get more to account for exclusions
                movie = await self._parse_movie_data(movie_data)
                if movie and movie.id not in exclude_movie_ids:
                    if not genre or genre.lower() in [g.lower() for g in movie.genres]:
                        movies.append(movie)
                        if len(movies) >= limit:
                            break
            
            print(f"✅ TMDb: Found {len(movies)} popular movies")
            return movies
        except Exception as e:
            print(f"❌ TMDb: Error getting popular movies: {e}")
            return []
    
    async def get_movies_by_actor(self, actor_name: str, limit: int = 10) -> List[Movie]:
        """Get movies featuring a specific actor."""
        print(f"🎭 TMDb: Getting movies for actor: '{actor_name}'")
        try:
            # First, search for the actor
            search_url = self._build_url("/search/person")
            search_params = {"query": actor_name, "language": "en-US"}
            headers = self._get_headers()
            print(f"🎭 TMDb: Searching for actor at: {search_url}")
            print(f"🎭 TMDb: Search params: {search_params}")
            
            search_response = await self.client.get(search_url, params=search_params, headers=headers)
            print(f"🎭 TMDb: Actor search response status: {search_response.status_code}")
            search_response.raise_for_status()
            
            search_data = search_response.json()
            print(f"🎭 TMDb: Found {len(search_data.get('results', []))} actor results")
            
            if not search_data.get("results"):
                print(f"❌ TMDb: No actors found for '{actor_name}'")
                return []
            
            # Get the first (most relevant) actor
            actor_id = search_data["results"][0]["id"]
            actor_name_found = search_data["results"][0].get("name", "Unknown")
            print(f"🎭 TMDb: Selected actor: {actor_name_found} (ID: {actor_id})")
            
            # Get movies by this actor
            movies_url = self._build_url(f"/person/{actor_id}/movie_credits")
            print(f"🎭 TMDb: Getting movies for actor ID {actor_id} at: {movies_url}")
            
            movies_response = await self.client.get(movies_url, headers=headers)
            print(f"🎭 TMDb: Movies response status: {movies_response.status_code}")
            movies_response.raise_for_status()
            
            movies_data = movies_response.json()
            print(f"🎭 TMDb: Found {len(movies_data.get('cast', []))} movies for {actor_name_found}")
            
            movies = []
            for movie_data in movies_data.get("cast", [])[:limit]:
                movie = await self._parse_movie_data(movie_data)
                if movie:
                    movies.append(movie)
                    print(f"🎬 TMDb: Parsed movie: {movie.title} ({movie.release_date[:4]})")
            
            print(f"✅ TMDb: Successfully returned {len(movies)} movies for {actor_name_found}")
            return movies
        except Exception as e:
            print(f"❌ TMDb: Error getting movies by actor {actor_name}: {e}")
            return []
    
    async def get_movie_details(self, movie_id: int) -> Optional[Movie]:
        """Get detailed information about a specific movie."""
        try:
            url = self._build_url(f"/movie/{movie_id}")
            params = {
                "language": "en-US",
                "append_to_response": "credits,images"
            }
            headers = self._get_headers()
            response = await self.client.get(url, params=params, headers=headers)
            response.raise_for_status()
            
            movie_data = response.json()
            return await self._parse_movie_data(movie_data, include_credits=True)
        except Exception as e:
            print(f"❌ Error getting movie details for {movie_id}: {e}")
            return None
    
    async def get_movies_by_preferences(self, preferences: UserPreferences, limit: int = 10, exclude_movie_ids: List[int] = None) -> List[Movie]:
        """Get movies based on user preferences, excluding already recommended movies."""
        print(f"🎯 TMDb: Getting movies by preferences: {preferences}")
        print(f"🎯 TMDb: Excluding {len(exclude_movie_ids) if exclude_movie_ids else 0} already recommended movies")
        
        if exclude_movie_ids is None:
            exclude_movie_ids = []
        
        try:
            movies = []
            
            # If actors are specified, get movies by actor first
            if preferences.actors:
                print(f"🎭 TMDb: Found {len(preferences.actors)} actors: {preferences.actors}")
                actor_movies_found = False
                
                for actor in preferences.actors:
                    print(f"🎭 TMDb: Getting movies for actor: {actor}")
                    actor_movies = await self.get_movies_by_actor(actor, limit=limit * 2)  # Get more to account for exclusions
                    print(f"🎭 TMDb: Found {len(actor_movies)} movies for {actor}")
                    
                    if actor_movies:
                        actor_movies_found = True
                        # Filter out already recommended movies
                        filtered_movies = [m for m in actor_movies if m.id not in exclude_movie_ids]
                        print(f"🎭 TMDb: After excluding already recommended: {len(filtered_movies)} movies")
                        movies.extend(filtered_movies)
                    else:
                        print(f"🎭 TMDb: No movies found for actor: {actor}")
                
                if actor_movies_found:
                    # Remove duplicates and limit results
                    seen_ids = set()
                    unique_movies = []
                    for movie in movies:
                        if movie.id not in seen_ids:
                            seen_ids.add(movie.id)
                            unique_movies.append(movie)
                            if len(unique_movies) >= limit:
                                break
                    
                    movies = unique_movies
                    print(f"🎭 TMDb: After deduplication: {len(movies)} unique movies")
                else:
                    print(f"🎭 TMDb: No movies found for any actors, will try other preferences")
            
            # If no actors, no movies found by actors, or not enough movies, get movies by other preferences
            if not preferences.actors or not movies or len(movies) < limit:
                print(f"🎯 TMDb: Getting movies by other preferences")
                # Build search parameters based on preferences
                params = {
                    "language": "en-US",
                    "sort_by": "popularity.desc",
                    "page": 1
                }
                
                # Add genre filter if specified (including mood-based genres)
                all_genres = list(preferences.genres) if preferences.genres else []
                
                # Add mood-based genres if mood is specified
                if preferences.mood:
                    mood_genres = self._get_mood_genres(preferences.mood)
                    all_genres.extend(mood_genres)
                    # Remove duplicates while preserving order
                    all_genres = list(dict.fromkeys(all_genres))
                
                if all_genres:
                    print(f"🎯 TMDb: Found genres (including mood): {all_genres}")
                    # Get genre IDs from TMDb
                    genre_ids = await self._get_genre_ids(all_genres)
                    if genre_ids:
                        params["with_genres"] = ",".join(map(str, genre_ids))
                        print(f"🎯 TMDb: Applied genre filter: {genre_ids}")
                
                # Add rating filter
                if preferences.min_rating > 0:
                    params["vote_average.gte"] = preferences.min_rating
                    print(f"🎯 TMDb: Applied min rating filter: {preferences.min_rating}")
                if preferences.max_rating < 10:
                    params["vote_average.lte"] = preferences.max_rating
                    print(f"🎯 TMDb: Applied max rating filter: {preferences.max_rating}")
                
                # Add year filter
                if preferences.year_range:
                    params["primary_release_date.gte"] = f"{preferences.year_range[0]}-01-01"
                    params["primary_release_date.lte"] = f"{preferences.year_range[1]}-12-31"
                    print(f"🎯 TMDb: Applied year filter: {preferences.year_range}")
                
                # Try multiple pages to get enough movies after exclusions
                page = 1
                max_pages = 5  # Limit to prevent infinite loops
                
                while len(movies) < limit and page <= max_pages:
                    params["page"] = page
                    url = self._build_url("/discover/movie")
                    headers = self._get_headers()
                    print(f"🎯 TMDb: Making discover request to: {url} (page {page})")
                    print(f"🎯 TMDb: Params: {params}")
                    
                    response = await self.client.get(url, params=params, headers=headers)
                    
                    response.raise_for_status()
                    
                    data = response.json()
                    results = data.get("results", [])
                    print(f"🎯 TMDb: Found {len(results)} results on page {page}")
                    
                    if not results:
                        print(f"🎯 TMDb: No more results on page {page}")
                        break
                    
                    for movie_data in results:
                        movie = await self._parse_movie_data(movie_data)
                        if movie and movie.id not in exclude_movie_ids:
                            # Additional filtering based on preferences
                            if self._matches_preferences(movie, preferences):
                                movies.append(movie)
                                print(f"🎬 TMDb: Added movie: {movie.title}")
                                if len(movies) >= limit:
                                    break
                            else:
                                print(f"❌ TMDb: Movie '{movie.title}' filtered out by preferences")
                        elif movie and movie.id in exclude_movie_ids:
                            print(f"⏭️ TMDb: Skipping already recommended movie: {movie.title}")
                        else:
                            print(f"❌ TMDb: Failed to parse movie data")
                    
                    if len(movies) >= limit:
                        break
                    
                    page += 1
                
                print(f"🎯 TMDb: Checked {page} pages to find movies")
            
            # If still no movies found, try popular movies as fallback
            if not movies:
                print(f"🎯 TMDb: No movies found by preferences, trying popular movies as fallback")
                try:
                    popular_movies = await self.get_popular_movies(limit=limit, exclude_movie_ids=exclude_movie_ids)
                    movies.extend(popular_movies[:limit])
                    print(f"🎯 TMDb: Added {len(popular_movies[:limit])} popular movies as fallback")
                except Exception as e:
                    print(f"❌ TMDb: Error getting popular movies as fallback: {e}")
            
            print(f"✅ TMDb: Successfully returned {len(movies)} movies by preferences")
            return movies[:limit]
        except Exception as e:
            print(f"❌ TMDb: Unexpected error getting movies by preferences: {e}")
            print(f"❌ TMDb: Error type: {type(e).__name__}")
            return []
    
    async def get_movies_by_preferences_ranked(self, preferences: UserPreferences, limit: int = 10, exclude_movie_ids: List[int] = None, user_feedback: List[Any] = None) -> List[Movie]:
        """Get movies based on user preferences with intelligent reranking, considering user feedback."""
        print(f"🎯 TMDb: Getting movies by preferences with ranking: {preferences}")
        print(f"🎯 TMDb: Excluding {len(exclude_movie_ids) if exclude_movie_ids else 0} already recommended movies")
        print(f"🎯 TMDb: Using {len(user_feedback) if user_feedback else 0} feedback items for ranking")
        
        if exclude_movie_ids is None:
            exclude_movie_ids = []
        
        if user_feedback is None:
            user_feedback = []
        
        try:
            # Get movies using the existing method
            movies = await self.get_movies_by_preferences(preferences, limit * 2, exclude_movie_ids)
            
            if not movies:
                print(f"🎯 TMDb: No movies found, returning empty list")
                return []
            
            # Calculate preference scores for all movies, considering user feedback
            scored_movies = []
            for movie in movies:
                score = self._calculate_preference_score_with_feedback(movie, preferences, user_feedback)
                scored_movies.append((movie, score))
                print(f"🎯 TMDb: Movie '{movie.title}' scored {score:.1f}/100")
            
            # Sort by preference score (highest first)
            scored_movies.sort(key=lambda x: x[1], reverse=True)
            
            # Return top movies
            ranked_movies = [movie for movie, score in scored_movies[:limit]]
            
            print(f"🎯 TMDb: Returning {len(ranked_movies)} ranked movies:")
            for i, (movie, score) in enumerate(scored_movies[:limit]):
                print(f"  {i+1}. {movie.title} (Score: {score:.1f}/100)")
            
            return ranked_movies
            
        except Exception as e:
            print(f"❌ TMDb: Error getting ranked movies by preferences: {e}")
            return []
    
    async def _get_genre_ids(self, genre_names: List[str]) -> List[int]:
        """Get TMDb genre IDs from genre names."""
        print(f"🎭 TMDb: Getting genre IDs for: {genre_names}")
        try:
            url = self._build_url("/genre/movie/list")
            headers = self._get_headers()
            print(f"🎭 TMDb: Making genre request to: {url}")
            print(f"🎭 TMDb: Headers: {headers}")
            
            response = await self.client.get(url, headers=headers)
            print(f"🎭 TMDb: Genre response status: {response.status_code}")
            
            response.raise_for_status()
            
            data = response.json()
            genre_map = {genre["name"].lower(): genre["id"] for genre in data.get("genres", [])}
            print(f"🎭 TMDb: Available genres: {list(genre_map.keys())}")
            
            genre_ids = []
            for genre_name in genre_names:
                if genre_name.lower() in genre_map:
                    genre_id = genre_map[genre_name.lower()]
                    genre_ids.append(genre_id)
                    print(f"🎭 TMDb: Mapped '{genre_name}' to ID: {genre_id}")
                else:
                    print(f"⚠️ TMDb: Genre '{genre_name}' not found in available genres")
            
            print(f"✅ TMDb: Found genre IDs: {genre_ids}")
            return genre_ids
        except Exception as e:
            print(f"❌ TMDb: Unexpected error getting genre IDs: {e}")
            print(f"❌ TMDb: Error type: {type(e).__name__}")
            return []
    
    def _matches_preferences(self, movie: Movie, preferences: UserPreferences) -> bool:
        """Check if a movie matches user preferences."""
        print(f"🎯 TMDb: Checking if movie '{movie.title}' matches preferences")
        
        # Check rating
        if movie.rating < preferences.min_rating or movie.rating > preferences.max_rating:
            print(f"❌ TMDb: Movie rating {movie.rating} outside range [{preferences.min_rating}, {preferences.max_rating}]")
            return False
        
        # Check language
        if preferences.language != "en" and movie.language != preferences.language:
            print(f"❌ TMDb: Movie language {movie.language} doesn't match preference {preferences.language}")
            return False
        
        # Check genres (if specified)
        if preferences.genres:
            movie_genres = [g.lower() for g in movie.genres]
            user_genres = [g.lower() for g in preferences.genres]
            print(f"🎯 TMDb: Checking genres - Movie: {movie_genres}, User: {user_genres}")
            if not any(genre in movie_genres for genre in user_genres):
                print(f"❌ TMDb: No matching genres found")
                return False
            else:
                print(f"✅ TMDb: Genre match found")
        
        # Check actors (if specified)
        if preferences.actors:
            movie_actors = [a.lower() for a in movie.actors]
            user_actors = [a.lower() for a in preferences.actors]
            print(f"🎯 TMDb: Checking actors - Movie: {movie_actors}, User: {user_actors}")
            if not any(actor in movie_actors for actor in user_actors):
                print(f"❌ TMDb: No matching actors found")
                return False
            else:
                print(f"✅ TMDb: Actor match found")
        
        print(f"✅ TMDb: Movie '{movie.title}' matches preferences")
        return True
    
    def _calculate_preference_score(self, movie: Movie, preferences: UserPreferences) -> float:
        """Calculate a preference score for a movie based on user preferences."""
        score = 0.0
        max_score = 0.0
        
        print(f"🎯 TMDb: Calculating preference score for '{movie.title}'")
        
        # 1. Rating Score (0-30 points)
        max_score += 30
        if preferences.min_rating <= movie.rating <= preferences.max_rating:
            # Higher score for movies closer to user's preferred rating range
            rating_score = 30 * (movie.rating / 10.0)
            score += rating_score
            print(f"🎯 TMDb: Rating score: {rating_score:.1f}/30")
        
        # 2. Genre Score (0-25 points)
        if preferences.genres:
            max_score += 25
            movie_genres = [g.lower() for g in movie.genres]
            user_genres = [g.lower() for g in preferences.genres]
            matching_genres = sum(1 for genre in user_genres if any(genre in mg for mg in movie_genres))
            if matching_genres > 0:
                genre_score = 25 * (matching_genres / len(user_genres))
                score += genre_score
                print(f"🎯 TMDb: Genre score: {genre_score:.1f}/25 ({matching_genres}/{len(user_genres)} genres)")
        
        # 3. Actor Score (0-25 points)
        if preferences.actors:
            max_score += 25
            movie_actors = [a.lower() for a in movie.actors]
            user_actors = [a.lower() for a in preferences.actors]
            matching_actors = sum(1 for actor in user_actors if any(actor in ma for ma in movie_actors))
            if matching_actors > 0:
                actor_score = 25 * (matching_actors / len(user_actors))
                score += actor_score
                print(f"🎯 TMDb: Actor score: {actor_score:.1f}/25 ({matching_actors}/{len(user_actors)} actors)")
        
        # 4. Year Score (0-10 points)
        if preferences.year_range:
            max_score += 10
            movie_year = int(movie.release_date[:4]) if movie.release_date else 0
            if preferences.year_range[0] <= movie_year <= preferences.year_range[1]:
                # Higher score for movies in the middle of the preferred range
                year_range = preferences.year_range[1] - preferences.year_range[0]
                if year_range > 0:
                    year_position = abs(movie_year - (preferences.year_range[0] + preferences.year_range[1]) / 2)
                    year_score = 10 * (1 - year_position / year_range)
                    score += max(0, year_score)
                    print(f"🎯 TMDb: Year score: {year_score:.1f}/10")
        
        # 5. Mood Score (0-20 points)
        if preferences.mood:
            max_score += 20
            mood_genres = self._get_mood_genres(preferences.mood)
            if mood_genres:
                movie_genres = [g.lower() for g in movie.genres]
                mood_genres_lower = [g.lower() for g in mood_genres]
                matching_mood_genres = sum(1 for genre in mood_genres_lower if any(genre in mg for mg in movie_genres))
                if matching_mood_genres > 0:
                    mood_score = 20 * (matching_mood_genres / len(mood_genres))
                    score += mood_score
                    print(f"🎯 TMDb: Mood score: {mood_score:.1f}/20 ({matching_mood_genres}/{len(mood_genres)} mood genres)")
        
        # 6. Popularity Bonus (0-10 points)
        max_score += 10
        # Use vote_count as a proxy for popularity
        if movie.vote_count > 1000:
            popularity_score = min(10, movie.vote_count / 10000 * 10)
            score += popularity_score
            print(f"🎯 TMDb: Popularity score: {popularity_score:.1f}/10")
        
        # Calculate final score as percentage
        final_score = (score / max_score) * 100 if max_score > 0 else 0
        print(f"🎯 TMDb: Final preference score for '{movie.title}': {final_score:.1f}/100")
        
        return final_score
    
    def _calculate_preference_score_with_feedback(self, movie: Movie, preferences: UserPreferences, user_feedback: List[Any]) -> float:
        """Calculate a preference score for a movie based on user preferences and feedback."""
        # Get base score from preferences
        base_score = self._calculate_preference_score(movie, preferences)
        
        if not user_feedback:
            return base_score
        
        print(f"🎯 TMDb: Calculating feedback-enhanced score for '{movie.title}'")
        
        # Initialize feedback bonus/penalty
        feedback_bonus = 0.0
        feedback_penalty = 0.0
        
        # Analyze user feedback to enhance scoring
        for feedback in user_feedback:
            try:
                # Extract feedback information
                feedback_type = getattr(feedback, 'feedback_type', None)
                rating = getattr(feedback, 'rating', 3)
                movie_id = getattr(feedback, 'movie_id', None)
                
                if not feedback_type or not movie_id:
                    continue
                
                # Check if this feedback is for a similar movie (same genres, actors, etc.)
                if feedback_type == "like" and rating >= 4:
                    # User liked a movie - check if current movie is similar
                    similarity_score = self._calculate_movie_similarity(movie, feedback)
                    if similarity_score > 0.3:  # Similarity threshold
                        feedback_bonus += similarity_score * 20  # Bonus for similar movies
                        print(f"🎯 TMDb: Feedback bonus for '{movie.title}': +{similarity_score * 20:.1f} (similar to liked movie)")
                
                elif feedback_type == "dislike" and rating <= 2:
                    # User disliked a movie - check if current movie is similar
                    similarity_score = self._calculate_movie_similarity(movie, feedback)
                    if similarity_score > 0.3:  # Similarity threshold
                        feedback_penalty += similarity_score * 30  # Penalty for similar movies
                        print(f"🎯 TMDb: Feedback penalty for '{movie.title}': -{similarity_score * 30:.1f} (similar to disliked movie)")
                
            except Exception as e:
                print(f"⚠️ TMDb: Error processing feedback: {e}")
                continue
        
        # Apply feedback adjustments
        final_score = base_score + feedback_bonus - feedback_penalty
        final_score = max(0, min(100, final_score))  # Clamp between 0 and 100
        
        print(f"🎯 TMDb: Feedback-enhanced score for '{movie.title}': {final_score:.1f}/100 (base: {base_score:.1f}, bonus: +{feedback_bonus:.1f}, penalty: -{feedback_penalty:.1f})")
        
        return final_score
    
    def _calculate_movie_similarity(self, movie: Movie, feedback: Any) -> float:
        """Calculate similarity between a movie and a feedback item."""
        try:
            # Get the movie details from the feedback
            feedback_movie_id = getattr(feedback, 'movie_id', None)
            if not feedback_movie_id:
                return 0.0
            
            # Check if it's the same movie (exact match)
            if movie.id == feedback_movie_id:
                return 1.0
            
            similarity_score = 0.0
            total_weight = 0.0
            
            # 1. Genre similarity (weight: 0.4)
            feedback_genres = getattr(feedback, 'movie_genres', [])
            if feedback_genres and movie.genres:
                feedback_genres_lower = [g.lower() for g in feedback_genres]
                movie_genres_lower = [g.lower() for g in movie.genres]
                
                # Calculate Jaccard similarity for genres
                intersection = len(set(feedback_genres_lower) & set(movie_genres_lower))
                union = len(set(feedback_genres_lower) | set(movie_genres_lower))
                
                if union > 0:
                    genre_similarity = intersection / union
                    similarity_score += genre_similarity * 0.4
                    total_weight += 0.4
                    print(f"🎯 TMDb: Genre similarity: {genre_similarity:.2f}")
            
            # 2. Actor similarity (weight: 0.3)
            feedback_actors = getattr(feedback, 'movie_actors', [])
            if feedback_actors and movie.actors:
                feedback_actors_lower = [a.lower() for a in feedback_actors]
                movie_actors_lower = [a.lower() for a in movie.actors]
                
                # Calculate Jaccard similarity for actors
                intersection = len(set(feedback_actors_lower) & set(movie_actors_lower))
                union = len(set(feedback_actors_lower) | set(movie_actors_lower))
                
                if union > 0:
                    actor_similarity = intersection / union
                    similarity_score += actor_similarity * 0.3
                    total_weight += 0.3
                    print(f"🎯 TMDb: Actor similarity: {actor_similarity:.2f}")
            
            # 3. Director similarity (weight: 0.1)
            feedback_director = getattr(feedback, 'movie_director', None)
            if feedback_director and movie.director:
                if feedback_director.lower() == movie.director.lower():
                    similarity_score += 0.1
                    total_weight += 0.1
                    print(f"🎯 TMDb: Director match: {feedback_director}")
            
            # 4. Rating similarity (weight: 0.1)
            feedback_rating = getattr(feedback, 'movie_rating', None)
            if feedback_rating and movie.rating:
                rating_diff = abs(feedback_rating - movie.rating)
                rating_similarity = max(0, 1 - (rating_diff / 10.0))  # Normalize to 0-1
                similarity_score += rating_similarity * 0.1
                total_weight += 0.1
                print(f"🎯 TMDb: Rating similarity: {rating_similarity:.2f}")
            
            # 5. Year similarity (weight: 0.1)
            feedback_year = getattr(feedback, 'movie_year', None)
            if feedback_year and movie.release_date:
                try:
                    movie_year = int(movie.release_date[:4])
                    year_diff = abs(feedback_year - movie_year)
                    year_similarity = max(0, 1 - (year_diff / 50.0))  # Normalize to 0-1, 50 years = 0 similarity
                    similarity_score += year_similarity * 0.1
                    total_weight += 0.1
                    print(f"🎯 TMDb: Year similarity: {year_similarity:.2f}")
                except (ValueError, IndexError):
                    pass
            
            # Calculate final similarity score
            if total_weight > 0:
                final_similarity = similarity_score / total_weight
            else:
                final_similarity = 0.0
            
            print(f"🎯 TMDb: Final similarity score: {final_similarity:.2f}")
            return final_similarity
            
        except Exception as e:
            print(f"⚠️ TMDb: Error calculating movie similarity: {e}")
            return 0.0
    
    async def _parse_movie_data(self, movie_data: Dict[str, Any], include_credits: bool = False) -> Optional[Movie]:
        """Parse movie data from TMDb API response."""
        try:
            # Extract basic movie information
            movie_id = movie_data.get("id")
            if not movie_id:
                print(f"⚠️ TMDb: Skipping movie - no ID found")
                return None
            
            title = movie_data.get("title", "")
            overview = movie_data.get("overview", "")
            release_date = movie_data.get("release_date", "")
            rating = movie_data.get("vote_average", 0.0)
            vote_count = movie_data.get("vote_count", 0)
            runtime = movie_data.get("runtime", 0)
            language = movie_data.get("original_language", "en")
            
            print(f"🎬 TMDb: Parsing movie: {title} (ID: {movie_id})")
            
            # Extract genres
            genres = []
            if "genres" in movie_data:
                genres = [genre["name"] for genre in movie_data["genres"]]
                print(f"🎬 TMDb: Found genres: {genres}")
            elif "genre_ids" in movie_data:
                # Map genre IDs to names using cached genre map
                await self._load_genre_map()
                genre_ids = movie_data["genre_ids"]
                genres = [self.genre_map.get(genre_id, f"Unknown-{genre_id}") for genre_id in genre_ids]
                print(f"🎬 TMDb: Mapped genre IDs {genre_ids} to genres: {genres}")
            
            # Extract poster and backdrop URLs
            poster_path = movie_data.get("poster_path", "")
            backdrop_path = movie_data.get("backdrop_path", "")
            poster_url = self._get_image_url(poster_path)
            backdrop_url = self._get_image_url(backdrop_path, "original")
            
            # Extract actors and director if credits are included
            actors = []
            director = ""
            
            if include_credits and "credits" in movie_data:
                credits = movie_data["credits"]
                
                # Get top 5 actors
                cast = credits.get("cast", [])
                actors = [person["name"] for person in cast[:5]]
                print(f"🎬 TMDb: Found actors: {actors}")
                
                # Get director
                crew = credits.get("crew", [])
                director_data = next((person for person in crew if person["job"] == "Director"), None)
                if director_data:
                    director = director_data["name"]
                    print(f"🎬 TMDb: Found director: {director}")
            
            movie = Movie(
                id=movie_id,
                title=title,
                overview=overview,
                release_date=release_date,
                rating=rating,
                vote_count=vote_count,
                genres=genres,
                actors=actors,
                director=director,
                poster_url=poster_url,
                backdrop_url=backdrop_url,
                runtime=runtime,
                language=language
            )
            
            print(f"✅ TMDb: Successfully parsed movie: {title}")
            return movie
        except Exception as e:
            print(f"❌ TMDb: Error parsing movie data: {e}")
            return None

# Global TMDb service instance
tmdb_service = TMDBService()

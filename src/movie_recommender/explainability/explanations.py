"""
Explanation Generator
=====================

Generate human-readable explanations for recommendations.
"""

import logging
from typing import List, Tuple, Optional, Dict, Set

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class ExplanationGenerator:
    """
    Generates textual explanations for movie recommendations.
    
    Supports multiple explanation styles:
    - Genre-based: "Because you enjoy Action movies"
    - Similarity-based: "Similar to movies you've rated highly"
    - Collaborative: "Users like you also enjoyed this"
    
    Example:
        >>> generator = ExplanationGenerator(movies_df, ratings_df)
        >>> explanation = generator.explain(user_id=1, item_id=100)
        >>> print(explanation)
        "Recommended because you enjoy Sci-Fi and Action movies."
    """
    
    def __init__(
        self,
        movies: pd.DataFrame,
        ratings: pd.DataFrame,
        min_rating_for_preference: float = 4.0,
    ):
        """
        Initialize the explanation generator.
        
        Args:
            movies: DataFrame with [item_id, title, genres]
            ratings: DataFrame with [user_id, item_id, rating]
            min_rating_for_preference: Minimum rating to consider as positive
        """
        self._movies = movies.set_index("item_id")
        self._ratings = ratings
        self._min_rating = min_rating_for_preference
        
        # Build user preference profiles
        self._user_genre_preferences: Dict[int, Dict[str, float]] = {}
        self._user_top_items: Dict[int, List[Tuple[int, float]]] = {}
        self._build_user_profiles()
    
    def _build_user_profiles(self) -> None:
        """Build user preference profiles from ratings."""
        for user_id in self._ratings["user_id"].unique():
            user_ratings = self._ratings[self._ratings["user_id"] == user_id]
            
            # Get highly-rated items
            high_ratings = user_ratings[user_ratings["rating"] >= self._min_rating]
            self._user_top_items[user_id] = [
                (row["item_id"], row["rating"])
                for _, row in high_ratings.nlargest(10, "rating").iterrows()
            ]
            
            # Compute genre preferences
            genre_scores: Dict[str, List[float]] = {}
            for _, row in user_ratings.iterrows():
                item_id = row["item_id"]
                rating = row["rating"]
                
                if item_id in self._movies.index:
                    genres = self._movies.loc[item_id].get("genres", "")
                    if pd.notna(genres) and genres:
                        for genre in genres.split("|"):
                            if genre not in genre_scores:
                                genre_scores[genre] = []
                            # Weight by rating deviation from neutral (3)
                            genre_scores[genre].append(rating - 3)
            
            # Average genre preferences
            self._user_genre_preferences[user_id] = {
                genre: np.mean(scores)
                for genre, scores in genre_scores.items()
                if len(scores) >= 2  # Need multiple data points
            }
    
    def explain(
        self,
        user_id: int,
        item_id: int,
        style: str = "auto",
    ) -> str:
        """
        Generate explanation for recommending an item to a user.
        
        Args:
            user_id: User identifier
            item_id: Recommended item identifier
            style: Explanation style - "auto", "genre", "similar", "collaborative"
            
        Returns:
            Human-readable explanation string
        """
        if item_id not in self._movies.index:
            return "Recommended based on your preferences."
        
        item = self._movies.loc[item_id]
        title = item.get("title", f"Movie {item_id}")
        genres = item.get("genres", "")
        genre_list = genres.split("|") if genres else []
        
        if style == "auto":
            # Choose best style based on available data
            if user_id in self._user_genre_preferences and genre_list:
                # Check if item matches user's preferred genres
                user_prefs = self._user_genre_preferences[user_id]
                matching_genres = [
                    g for g in genre_list
                    if g in user_prefs and user_prefs[g] > 0.5
                ]
                if matching_genres:
                    return self._genre_explanation(matching_genres)
            
            # Fallback to similarity
            if user_id in self._user_top_items:
                return self._similarity_explanation(user_id, item_id, genre_list)
            
            return self._collaborative_explanation()
        
        elif style == "genre":
            return self._genre_explanation(genre_list)
        elif style == "similar":
            return self._similarity_explanation(user_id, item_id, genre_list)
        elif style == "collaborative":
            return self._collaborative_explanation()
        else:
            return "Recommended based on your preferences."
    
    def _genre_explanation(self, genres: List[str]) -> str:
        """Generate genre-based explanation."""
        if not genres:
            return "Recommended based on your content preferences."
        
        if len(genres) == 1:
            return f"Recommended because you enjoy {genres[0]} movies."
        elif len(genres) == 2:
            return f"Recommended because you enjoy {genres[0]} and {genres[1]} movies."
        else:
            genre_str = ", ".join(genres[:-1]) + f", and {genres[-1]}"
            return f"Recommended because you enjoy {genre_str} movies."
    
    def _similarity_explanation(
        self,
        user_id: int,
        item_id: int,
        item_genres: List[str],
    ) -> str:
        """Generate similarity-based explanation."""
        if user_id not in self._user_top_items:
            return "Similar to movies you've enjoyed."
        
        top_items = self._user_top_items[user_id]
        
        # Find a similar highly-rated item
        for liked_item_id, _ in top_items:
            if liked_item_id in self._movies.index:
                liked_item = self._movies.loc[liked_item_id]
                liked_genres = liked_item.get("genres", "").split("|")
                
                # Check for genre overlap
                overlap = set(item_genres) & set(liked_genres)
                if overlap:
                    liked_title = liked_item.get("title", "")
                    # Clean title (remove year)
                    if "(" in liked_title:
                        liked_title = liked_title[:liked_title.rfind("(")].strip()
                    
                    return f"Similar to '{liked_title}' which you rated highly."
        
        return "Matches your taste based on similar movies you've enjoyed."
    
    def _collaborative_explanation(self) -> str:
        """Generate collaborative filtering explanation."""
        return "Users with similar taste have rated this highly."
    
    def explain_batch(
        self,
        user_id: int,
        item_ids: List[int],
    ) -> List[Tuple[int, str]]:
        """
        Generate explanations for multiple recommendations.
        
        Args:
            user_id: User identifier
            item_ids: List of recommended item IDs
            
        Returns:
            List of (item_id, explanation) tuples
        """
        return [(item_id, self.explain(user_id, item_id)) for item_id in item_ids]
    
    def get_user_preferences_summary(self, user_id: int) -> str:
        """
        Get a summary of user's preferences.
        
        Args:
            user_id: User identifier
            
        Returns:
            Summary string of user preferences
        """
        if user_id not in self._user_genre_preferences:
            return "No preference data available."
        
        prefs = self._user_genre_preferences[user_id]
        if not prefs:
            return "No clear genre preferences detected."
        
        # Sort by preference strength
        sorted_prefs = sorted(prefs.items(), key=lambda x: x[1], reverse=True)
        
        # Get top liked and disliked
        liked = [g for g, score in sorted_prefs if score > 0.5][:3]
        disliked = [g for g, score in sorted_prefs if score < -0.5][:2]
        
        parts = []
        if liked:
            parts.append(f"Enjoys: {', '.join(liked)}")
        if disliked:
            parts.append(f"Tends to avoid: {', '.join(disliked)}")
        
        return ". ".join(parts) if parts else "Diverse taste across genres."

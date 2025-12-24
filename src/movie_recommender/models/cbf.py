"""
Content-Based Filtering Model
=============================

TF-IDF based content filtering using movie genres and metadata.
"""

import logging
from typing import List, Tuple, Optional, Set, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.models.base import BaseRecommender

logger = logging.getLogger(__name__)


class ContentBasedFilter(BaseRecommender):
    """
    Content-based filtering using TF-IDF on movie features.
    
    Builds item profiles from genres and other metadata,
    then constructs user profiles from their rated items.
    
    Example:
        >>> cbf = ContentBasedFilter()
        >>> cbf.fit(ratings_df, movies_df)
        >>> recommendations = cbf.recommend(user_id=1, n=10)
    """
    
    def __init__(
        self,
        use_genres: bool = True,
        use_title: bool = False,
        min_df: int = 1,
        max_df: float = 0.95,
        name: str = "ContentBasedFilter",
    ):
        """
        Initialize the CBF model.
        
        Args:
            use_genres: Whether to use genre features
            use_title: Whether to use title words as features
            min_df: Minimum document frequency for TF-IDF
            max_df: Maximum document frequency for TF-IDF
            name: Model name
        """
        super().__init__(name=name)
        self.use_genres = use_genres
        self.use_title = use_title
        self.min_df = min_df
        self.max_df = max_df
        
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._item_features: Optional[np.ndarray] = None
        self._item_id_to_idx: Dict[int, int] = {}
        self._idx_to_item_id: Dict[int, int] = {}
        self._user_profiles: Dict[int, np.ndarray] = {}
        self._user_rated_items: Dict[int, Set[int]] = {}
        self._all_items: Set[int] = set()
        self._items_df: Optional[pd.DataFrame] = None
    
    def fit(
        self,
        ratings: pd.DataFrame,
        items: pd.DataFrame,
        **kwargs
    ) -> "ContentBasedFilter":
        """
        Train the content-based model.
        
        Args:
            ratings: DataFrame with [user_id, item_id, rating] columns
            items: DataFrame with [item_id, title, genres] columns
            
        Returns:
            self
        """
        logger.info(f"Fitting {self.name} with {len(items)} items...")
        
        if items is None:
            raise ValueError("CBF requires item metadata (movies DataFrame)")
        
        self._items_df = items.copy()
        
        # Build item ID mappings
        self._item_id_to_idx = {
            iid: idx for idx, iid in enumerate(items["item_id"])
        }
        self._idx_to_item_id = {
            idx: iid for iid, idx in self._item_id_to_idx.items()
        }
        self._all_items = set(items["item_id"])
        
        # Build content strings for TF-IDF
        content_strings = self._build_content_strings(items)
        
        # Fit TF-IDF vectorizer
        self._vectorizer = TfidfVectorizer(
            min_df=self.min_df,
            max_df=self.max_df,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._item_features = self._vectorizer.fit_transform(content_strings)
        
        logger.info(
            f"Built feature matrix: {self._item_features.shape[0]} items, "
            f"{self._item_features.shape[1]} features"
        )
        
        # Build user profiles from ratings
        self._build_user_profiles(ratings)
        
        self._is_fitted = True
        logger.info(f"Training complete. Built {len(self._user_profiles)} user profiles.")
        
        return self
    
    def _build_content_strings(self, items: pd.DataFrame) -> List[str]:
        """Build content strings for TF-IDF from item metadata."""
        content_strings = []
        
        for _, row in items.iterrows():
            parts = []
            
            if self.use_genres and "genres" in row and pd.notna(row["genres"]):
                # Replace pipe separators with spaces
                genres = row["genres"].replace("|", " ").replace("-", "")
                parts.append(genres)
            
            if self.use_title and "title" in row and pd.notna(row["title"]):
                # Extract words from title (removing year in parentheses)
                title = row["title"]
                # Remove year like "(1995)"
                import re
                title = re.sub(r"\(\d{4}\)", "", title)
                parts.append(title)
            
            content_strings.append(" ".join(parts).lower())
        
        return content_strings
    
    def _build_user_profiles(self, ratings: pd.DataFrame) -> None:
        """Build user profiles as weighted averages of item features."""
        # Store user-item ratings
        self._user_rated_items = (
            ratings.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )
        
        # Build weighted profile for each user
        for user_id in ratings["user_id"].unique():
            user_ratings = ratings[ratings["user_id"] == user_id]
            
            # Get item indices and ratings
            indices = []
            weights = []
            
            for _, row in user_ratings.iterrows():
                if row["item_id"] in self._item_id_to_idx:
                    idx = self._item_id_to_idx[row["item_id"]]
                    indices.append(idx)
                    # Use rating as weight (center around 3 for 1-5 scale)
                    weights.append(row["rating"] - 3.0)
            
            if indices:
                # Weighted average of item features
                item_vectors = self._item_features[indices].toarray()
                weights = np.array(weights).reshape(-1, 1)
                
                # Normalize weights
                if np.sum(np.abs(weights)) > 0:
                    profile = np.sum(item_vectors * weights, axis=0) / np.sum(np.abs(weights))
                else:
                    profile = np.mean(item_vectors, axis=0)
                
                self._user_profiles[user_id] = profile
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict relevance score for a user-item pair.
        
        Note: CBF returns similarity scores [0, 1], not ratings.
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            Cosine similarity score
        """
        self._check_fitted()
        
        if user_id not in self._user_profiles:
            return 0.0
        
        if item_id not in self._item_id_to_idx:
            return 0.0
        
        user_profile = self._user_profiles[user_id].reshape(1, -1)
        item_idx = self._item_id_to_idx[item_id]
        item_vector = self._item_features[item_idx].toarray()
        
        similarity = cosine_similarity(user_profile, item_vector)[0][0]
        return float(similarity)
    
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        candidate_items: Optional[Set[int]] = None,
        **kwargs
    ) -> List[Tuple[int, float]]:
        """
        Get top-N recommendations for a user.
        
        Args:
            user_id: User to recommend for
            n: Number of recommendations
            exclude_seen: Whether to exclude items already rated
            candidate_items: Optional set of items to consider
            
        Returns:
            List of (item_id, score) tuples
        """
        self._check_fitted()
        
        if user_id not in self._user_profiles:
            logger.warning(f"User {user_id} not in training set, returning popular items")
            return self._popular_fallback(n)
        
        if candidate_items is not None:
            candidates = candidate_items & self._all_items
        else:
            candidates = self._all_items
        
        if exclude_seen and user_id in self._user_rated_items:
            candidates = candidates - self._user_rated_items[user_id]
        
        # Compute similarities with user profile
        user_profile = self._user_profiles[user_id].reshape(1, -1)
        
        predictions = []
        for item_id in candidates:
            if item_id in self._item_id_to_idx:
                idx = self._item_id_to_idx[item_id]
                item_vector = self._item_features[idx].toarray()
                similarity = cosine_similarity(user_profile, item_vector)[0][0]
                predictions.append((item_id, float(similarity)))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]
    
    def _popular_fallback(self, n: int) -> List[Tuple[int, float]]:
        """Return popular items when user has no profile."""
        # Return first n items with zero scores as fallback
        items = list(self._all_items)[:n]
        return [(iid, 0.0) for iid in items]
    
    def get_similar_items(
        self,
        item_id: int,
        n: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Find items similar to a given item based on content.
        
        Args:
            item_id: Reference item
            n: Number of similar items to return
            
        Returns:
            List of (item_id, similarity_score) tuples
        """
        self._check_fitted()
        
        if item_id not in self._item_id_to_idx:
            logger.warning(f"Item {item_id} not in item set")
            return []
        
        idx = self._item_id_to_idx[item_id]
        item_vector = self._item_features[idx]
        
        # Compute similarity with all items
        similarities = cosine_similarity(item_vector, self._item_features)[0]
        
        # Get top-n (excluding self)
        similar_indices = np.argsort(similarities)[::-1]
        
        results = []
        for other_idx in similar_indices:
            if other_idx == idx:
                continue
            other_id = self._idx_to_item_id[other_idx]
            results.append((other_id, float(similarities[other_idx])))
            if len(results) >= n:
                break
        
        return results
    
    def get_item_features(self, item_id: int) -> Optional[List[str]]:
        """Get the important features for an item."""
        self._check_fitted()
        
        if item_id not in self._item_id_to_idx:
            return None
        
        idx = self._item_id_to_idx[item_id]
        item_vector = self._item_features[idx].toarray()[0]
        
        # Get top features
        feature_names = self._vectorizer.get_feature_names_out()
        top_indices = np.argsort(item_vector)[::-1][:10]
        
        top_features = [
            feature_names[i] for i in top_indices if item_vector[i] > 0
        ]
        
        return top_features
    
    def explain_recommendation(
        self,
        user_id: int,
        item_id: int,
    ) -> str:
        """
        Generate explanation for why an item was recommended.
        
        Args:
            user_id: User identifier
            item_id: Recommended item identifier
            
        Returns:
            Human-readable explanation string
        """
        self._check_fitted()
        
        if user_id not in self._user_profiles:
            return "No user profile available."
        
        if item_id not in self._item_id_to_idx:
            return "Item not found."
        
        # Get item's genres
        item_row = self._items_df[self._items_df["item_id"] == item_id]
        if item_row.empty:
            return "Item metadata not found."
        
        genres = item_row.iloc[0].get("genres", "")
        if genres:
            genres = genres.replace("|", ", ")
            return f"Recommended because you enjoy {genres} movies."
        
        return "Recommended based on content similarity to your preferences."

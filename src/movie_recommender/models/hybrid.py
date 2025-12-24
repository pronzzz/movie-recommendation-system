"""
Hybrid Recommender Model
========================

Combines Collaborative Filtering and Content-Based Filtering.
"""

import logging
from typing import List, Tuple, Optional, Set

import numpy as np
import pandas as pd

from movie_recommender.models.base import BaseRecommender
from movie_recommender.models.cf import CollaborativeFilter
from movie_recommender.models.cbf import ContentBasedFilter

logger = logging.getLogger(__name__)


class HybridRecommender(BaseRecommender):
    """
    Hybrid recommender combining CF and CBF scores.
    
    Uses a weighted combination strategy with adaptive alpha
    for cold-start users (who get more CBF weight).
    
    Example:
        >>> hybrid = HybridRecommender(alpha=0.7)
        >>> hybrid.fit(ratings_df, movies_df)
        >>> recommendations = hybrid.recommend(user_id=1, n=10, explain=True)
    """
    
    def __init__(
        self,
        alpha: float = 0.7,
        cold_start_threshold: int = 5,
        cf_params: Optional[dict] = None,
        cbf_params: Optional[dict] = None,
        name: str = "HybridRecommender",
    ):
        """
        Initialize the hybrid model.
        
        Args:
            alpha: Weight for CF scores (1-alpha for CBF).
                   Higher alpha = more collaborative filtering.
            cold_start_threshold: Number of ratings below which
                                  a user is considered cold-start
            cf_params: Parameters for CollaborativeFilter
            cbf_params: Parameters for ContentBasedFilter
            name: Model name
        """
        super().__init__(name=name)
        self.alpha = alpha
        self.cold_start_threshold = cold_start_threshold
        
        # Initialize component models
        cf_params = cf_params or {}
        cbf_params = cbf_params or {}
        
        self._cf = CollaborativeFilter(**cf_params)
        self._cbf = ContentBasedFilter(**cbf_params)
        
        self._user_rating_counts: dict = {}
        self._all_items: Set[int] = set()
        self._user_rated_items: dict = {}
        self._items_df: Optional[pd.DataFrame] = None
    
    def fit(
        self,
        ratings: pd.DataFrame,
        items: pd.DataFrame,
        verbose: bool = True,
        **kwargs
    ) -> "HybridRecommender":
        """
        Train both CF and CBF models.
        
        Args:
            ratings: DataFrame with [user_id, item_id, rating] columns
            items: DataFrame with [item_id, title, genres] columns
            verbose: Whether to print progress
            
        Returns:
            self
        """
        logger.info(f"Fitting {self.name}...")
        
        # Store items for explanations
        self._items_df = items.copy()
        
        # Compute user rating counts for cold-start detection
        self._user_rating_counts = ratings.groupby("user_id").size().to_dict()
        
        # Store all items
        self._all_items = set(ratings["item_id"].unique())
        self._user_rated_items = (
            ratings.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )
        
        # Train component models
        logger.info("Training Collaborative Filter...")
        self._cf.fit(ratings, items, verbose=verbose)
        
        logger.info("Training Content-Based Filter...")
        self._cbf.fit(ratings, items)
        
        self._is_fitted = True
        logger.info(f"{self.name} training complete.")
        
        return self
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict combined score for a user-item pair.
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            Combined prediction score
        """
        self._check_fitted()
        
        # Get adaptive alpha based on user's rating count
        alpha = self._get_adaptive_alpha(user_id)
        
        # Get scores from both models
        cf_score = self._cf.predict(user_id, item_id)
        cbf_score = self._cbf.predict(user_id, item_id)
        
        # Normalize CBF score to rating scale (rough approximation)
        # CBF returns similarity [0, 1], scale to match CF [1, 5]
        cbf_score_scaled = 1 + cbf_score * 4
        
        # Weighted combination
        combined_score = alpha * cf_score + (1 - alpha) * cbf_score_scaled
        
        return combined_score
    
    def _get_adaptive_alpha(self, user_id: int) -> float:
        """
        Get adaptive alpha weight based on user's interaction count.
        
        Cold-start users get lower alpha (more CBF weight).
        """
        n_ratings = self._user_rating_counts.get(user_id, 0)
        
        if n_ratings < self.cold_start_threshold:
            # Linear interpolation: 0 ratings -> alpha=0.2, threshold -> alpha
            ratio = n_ratings / self.cold_start_threshold
            return 0.2 + ratio * (self.alpha - 0.2)
        
        return self.alpha
    
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        explain: bool = False,
        candidate_items: Optional[Set[int]] = None,
        **kwargs
    ) -> List[Tuple]:
        """
        Get top-N recommendations for a user.
        
        Args:
            user_id: User to recommend for
            n: Number of recommendations
            exclude_seen: Whether to exclude items already rated
            explain: Whether to include explanations
            candidate_items: Optional set of items to consider
            
        Returns:
            If explain=False: List of (item_id, score) tuples
            If explain=True: List of (item_id, score, explanation) tuples
        """
        self._check_fitted()
        
        # Determine candidates
        if candidate_items is not None:
            candidates = candidate_items
        else:
            candidates = self._all_items
        
        if exclude_seen and user_id in self._user_rated_items:
            candidates = candidates - self._user_rated_items[user_id]
        
        # Get adaptive alpha
        alpha = self._get_adaptive_alpha(user_id)
        
        # Score all candidates
        predictions = []
        for item_id in candidates:
            cf_score = self._cf.predict(user_id, item_id)
            cbf_score = self._cbf.predict(user_id, item_id)
            cbf_score_scaled = 1 + cbf_score * 4
            
            combined = alpha * cf_score + (1 - alpha) * cbf_score_scaled
            predictions.append((item_id, combined, cf_score, cbf_score))
        
        # Sort by combined score
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_n = predictions[:n]
        
        if explain:
            results = []
            for item_id, score, cf_score, cbf_score in top_n:
                explanation = self._generate_explanation(
                    user_id, item_id, alpha, cf_score, cbf_score
                )
                results.append((item_id, score, explanation))
            return results
        else:
            return [(item_id, score) for item_id, score, _, _ in top_n]
    
    def _generate_explanation(
        self,
        user_id: int,
        item_id: int,
        alpha: float,
        cf_score: float,
        cbf_score: float,
    ) -> str:
        """Generate human-readable explanation for recommendation."""
        # Get item info
        item_info = self._items_df[self._items_df["item_id"] == item_id]
        if item_info.empty:
            return "Recommended based on your preferences."
        
        item = item_info.iloc[0]
        title = item.get("title", f"Item {item_id}")
        genres = item.get("genres", "").replace("|", ", ")
        
        # Determine dominant factor
        if alpha > 0.6:
            # CF dominant
            similar_items = self._cf.get_similar_items(item_id, n=3)
            if similar_items:
                return f"Users who liked similar movies also enjoyed '{title}'."
            return f"Recommended based on viewing patterns of similar users."
        elif cbf_score > 0.5:
            # CBF strong match
            if genres:
                return f"Recommended because you enjoy {genres} movies."
            return f"Matches your content preferences."
        else:
            # Balanced
            if genres:
                return f"'{title}' ({genres}) matches your taste profile."
            return f"Recommended based on your viewing history."
    
    def get_item_title(self, item_id: int) -> str:
        """Get the title for an item ID."""
        if self._items_df is None:
            return f"Item {item_id}"
        
        item = self._items_df[self._items_df["item_id"] == item_id]
        if item.empty:
            return f"Item {item_id}"
        
        return item.iloc[0].get("title", f"Item {item_id}")
    
    @property
    def cf_model(self) -> CollaborativeFilter:
        """Access the underlying CF model."""
        return self._cf
    
    @property
    def cbf_model(self) -> ContentBasedFilter:
        """Access the underlying CBF model."""
        return self._cbf

"""
Collaborative Filtering Model
=============================

SVD-based matrix factorization for collaborative filtering.
"""

import logging
from typing import List, Tuple, Optional, Set

import numpy as np
import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import cross_validate

from movie_recommender.models.base import BaseRecommender

logger = logging.getLogger(__name__)


class CollaborativeFilter(BaseRecommender):
    """
    Collaborative filtering using SVD matrix factorization.
    
    Uses the surprise library for efficient SVD decomposition.
    Learns latent factors for users and items from the rating matrix.
    
    Example:
        >>> cf = CollaborativeFilter(n_factors=50)
        >>> cf.fit(ratings_df)
        >>> score = cf.predict(user_id=1, item_id=100)
        >>> recommendations = cf.recommend(user_id=1, n=10)
    """
    
    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42,
        name: str = "CollaborativeFilter",
    ):
        """
        Initialize the CF model.
        
        Args:
            n_factors: Number of latent factors
            n_epochs: Number of training epochs
            lr_all: Learning rate for all parameters
            reg_all: Regularization term for all parameters
            random_state: Random seed for reproducibility
            name: Model name
        """
        super().__init__(name=name)
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state
        
        self._model: Optional[SVD] = None
        self._trainset = None
        self._all_items: Set[int] = set()
        self._user_rated_items: dict = {}
        self._item_popularity: dict = {}
        self._global_mean: float = 0.0
        self._rating_scale: Tuple[float, float] = (1.0, 5.0)
    
    def fit(
        self,
        ratings: pd.DataFrame,
        items: Optional[pd.DataFrame] = None,
        verbose: bool = True,
        **kwargs
    ) -> "CollaborativeFilter":
        """
        Train the SVD model on ratings data.
        
        Args:
            ratings: DataFrame with [user_id, item_id, rating] columns
            items: Not used for CF, kept for API compatibility
            verbose: Whether to print training progress
            
        Returns:
            self
        """
        logger.info(f"Fitting {self.name} with {len(ratings)} ratings...")
        
        # Store rating scale
        self._rating_scale = (ratings["rating"].min(), ratings["rating"].max())
        self._global_mean = ratings["rating"].mean()
        
        # Build user-item interaction mapping
        self._all_items = set(ratings["item_id"].unique())
        self._user_rated_items = (
            ratings.groupby("user_id")["item_id"]
            .apply(set)
            .to_dict()
        )
        
        # Compute item popularity (for cold-start fallback)
        item_counts = ratings["item_id"].value_counts()
        total = len(ratings)
        self._item_popularity = (item_counts / total).to_dict()
        
        # Prepare data for surprise
        reader = Reader(rating_scale=self._rating_scale)
        data = Dataset.load_from_df(
            ratings[["user_id", "item_id", "rating"]], reader
        )
        
        # Build trainset
        self._trainset = data.build_full_trainset()
        
        # Initialize and train SVD
        self._model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
            verbose=verbose,
        )
        self._model.fit(self._trainset)
        
        self._is_fitted = True
        logger.info(f"Training complete. Learned {self.n_factors} latent factors.")
        
        return self
    
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            Predicted rating
        """
        self._check_fitted()
        
        prediction = self._model.predict(user_id, item_id)
        return prediction.est
    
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
            exclude_seen: Whether to exclude items already rated by user
            candidate_items: Optional set of items to consider
            
        Returns:
            List of (item_id, score) tuples
        """
        self._check_fitted()
        
        # Determine candidate items
        if candidate_items is not None:
            candidates = candidate_items
        else:
            candidates = self._all_items
        
        # Exclude seen items if requested
        if exclude_seen and user_id in self._user_rated_items:
            candidates = candidates - self._user_rated_items[user_id]
        
        # Predict scores for all candidates
        predictions = []
        for item_id in candidates:
            score = self.predict(user_id, item_id)
            predictions.append((item_id, score))
        
        # Sort by score descending and return top-n
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]
    
    def get_similar_items(
        self,
        item_id: int,
        n: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Find items similar to a given item based on latent factors.
        
        Args:
            item_id: Reference item
            n: Number of similar items to return
            
        Returns:
            List of (item_id, similarity_score) tuples
        """
        self._check_fitted()
        
        # Get item's inner id
        try:
            inner_iid = self._trainset.to_inner_iid(item_id)
        except ValueError:
            logger.warning(f"Item {item_id} not in training set")
            return []
        
        # Get item latent vector
        item_vector = self._model.qi[inner_iid]
        
        # Compute similarity with all items
        similarities = []
        for other_inner_iid in range(self._trainset.n_items):
            if other_inner_iid == inner_iid:
                continue
            other_vector = self._model.qi[other_inner_iid]
            sim = np.dot(item_vector, other_vector) / (
                np.linalg.norm(item_vector) * np.linalg.norm(other_vector) + 1e-8
            )
            raw_iid = self._trainset.to_raw_iid(other_inner_iid)
            similarities.append((raw_iid, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:n]
    
    def get_user_embedding(self, user_id: int) -> Optional[np.ndarray]:
        """Get the latent factor embedding for a user."""
        self._check_fitted()
        try:
            inner_uid = self._trainset.to_inner_uid(user_id)
            return self._model.pu[inner_uid]
        except ValueError:
            return None
    
    def get_item_embedding(self, item_id: int) -> Optional[np.ndarray]:
        """Get the latent factor embedding for an item."""
        self._check_fitted()
        try:
            inner_iid = self._trainset.to_inner_iid(item_id)
            return self._model.qi[inner_iid]
        except ValueError:
            return None
    
    def cross_validate(
        self,
        ratings: pd.DataFrame,
        cv: int = 5,
        measures: List[str] = ["rmse", "mae"],
    ) -> dict:
        """
        Perform cross-validation on the model.
        
        Args:
            ratings: Ratings DataFrame
            cv: Number of folds
            measures: Metrics to compute
            
        Returns:
            Dictionary with CV results
        """
        reader = Reader(rating_scale=(ratings["rating"].min(), ratings["rating"].max()))
        data = Dataset.load_from_df(
            ratings[["user_id", "item_id", "rating"]], reader
        )
        
        model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
        )
        
        results = cross_validate(model, data, measures=measures, cv=cv, verbose=True)
        return results

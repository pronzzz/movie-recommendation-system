"""
Base Recommender Interface
==========================

Abstract base class defining the recommender API.
"""

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Any

import pandas as pd


class BaseRecommender(ABC):
    """
    Abstract base class for all recommender models.
    
    All recommenders must implement:
    - fit(): Train the model on ratings/item data
    - predict(): Predict rating for a user-item pair
    - recommend(): Get top-N recommendations for a user
    """
    
    def __init__(self, name: str = "BaseRecommender"):
        """
        Initialize the recommender.
        
        Args:
            name: Human-readable name for the model
        """
        self.name = name
        self._is_fitted = False
    
    @abstractmethod
    def fit(
        self,
        ratings: pd.DataFrame,
        items: Optional[pd.DataFrame] = None,
        **kwargs
    ) -> "BaseRecommender":
        """
        Train the recommender on data.
        
        Args:
            ratings: DataFrame with columns [user_id, item_id, rating]
            items: Optional DataFrame with item metadata (for content-based)
            **kwargs: Additional model-specific parameters
            
        Returns:
            self for chaining
        """
        pass
    
    @abstractmethod
    def predict(self, user_id: int, item_id: int) -> float:
        """
        Predict rating for a user-item pair.
        
        Args:
            user_id: User identifier
            item_id: Item identifier
            
        Returns:
            Predicted rating
        """
        pass
    
    @abstractmethod
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
        **kwargs
    ) -> List[Tuple[int, float]]:
        """
        Get top-N item recommendations for a user.
        
        Args:
            user_id: User to recommend for
            n: Number of recommendations
            exclude_seen: Whether to exclude items already rated by user
            **kwargs: Additional parameters (e.g., explain=True)
            
        Returns:
            List of (item_id, score) tuples, sorted by score descending
        """
        pass
    
    def predict_batch(
        self,
        user_item_pairs: List[Tuple[int, int]]
    ) -> List[float]:
        """
        Predict ratings for multiple user-item pairs.
        
        Args:
            user_item_pairs: List of (user_id, item_id) tuples
            
        Returns:
            List of predicted ratings
        """
        return [self.predict(uid, iid) for uid, iid in user_item_pairs]
    
    def is_fitted(self) -> bool:
        """Check if model has been trained."""
        return self._is_fitted
    
    def _check_fitted(self) -> None:
        """Raise error if model is not fitted."""
        if not self._is_fitted:
            raise RuntimeError(
                f"{self.name} has not been fitted. Call fit() first."
            )
    
    def __repr__(self) -> str:
        fitted_str = "fitted" if self._is_fitted else "not fitted"
        return f"{self.__class__.__name__}(name='{self.name}', {fitted_str})"

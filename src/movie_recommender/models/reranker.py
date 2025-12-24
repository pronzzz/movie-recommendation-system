"""
Diversity Re-ranker
===================

MMR-based re-ranking to promote diversity in recommendations.
"""

import logging
from typing import List, Tuple, Optional, Callable

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class DiversityReranker:
    """
    Re-ranks recommendations to promote diversity using MMR.
    
    Maximal Marginal Relevance (MMR) balances relevance and diversity
    by penalizing candidates similar to already-selected items.
    
    Example:
        >>> reranker = DiversityReranker(lambda_param=0.5)
        >>> diverse_recs = reranker.rerank(recommendations, item_features)
    """
    
    def __init__(
        self,
        lambda_param: float = 0.5,
        similarity_fn: Optional[Callable] = None,
    ):
        """
        Initialize the diversity re-ranker.
        
        Args:
            lambda_param: Trade-off between relevance (1.0) and diversity (0.0).
                          Higher values favor relevance.
            similarity_fn: Optional custom similarity function.
                           Signature: (item_id_1, item_id_2) -> float
        """
        self.lambda_param = lambda_param
        self.similarity_fn = similarity_fn
        self._item_features: Optional[np.ndarray] = None
        self._item_id_to_idx: dict = {}
    
    def set_item_features(
        self,
        item_features: np.ndarray,
        item_id_to_idx: dict,
    ) -> None:
        """
        Set item feature matrix for similarity computation.
        
        Args:
            item_features: Item feature matrix (n_items, n_features)
            item_id_to_idx: Mapping from item IDs to matrix indices
        """
        self._item_features = item_features
        self._item_id_to_idx = item_id_to_idx
    
    def rerank(
        self,
        recommendations: List[Tuple[int, float]],
        n: Optional[int] = None,
        item_features: Optional[np.ndarray] = None,
        item_id_to_idx: Optional[dict] = None,
    ) -> List[Tuple[int, float]]:
        """
        Re-rank recommendations using MMR for diversity.
        
        Args:
            recommendations: List of (item_id, score) tuples
            n: Number of items to return (default: all)
            item_features: Optional item feature matrix
            item_id_to_idx: Optional mapping from item IDs to indices
            
        Returns:
            Re-ranked list of (item_id, score) tuples
        """
        if not recommendations:
            return []
        
        # Use provided features or stored features
        if item_features is not None and item_id_to_idx is not None:
            self._item_features = item_features
            self._item_id_to_idx = item_id_to_idx
        
        if self._item_features is None:
            logger.warning("No item features available, returning original order")
            return recommendations[:n] if n else recommendations
        
        n = n or len(recommendations)
        n = min(n, len(recommendations))
        
        # Initialize
        candidates = list(recommendations)
        selected = []
        
        # Iteratively select items
        while len(selected) < n and candidates:
            best_mmr = float('-inf')
            best_idx = 0
            
            for i, (item_id, score) in enumerate(candidates):
                # Compute MMR score
                relevance = score
                
                # Compute max similarity to selected items
                if selected:
                    max_sim = max(
                        self._get_similarity(item_id, sel_item)
                        for sel_item, _ in selected
                    )
                else:
                    max_sim = 0.0
                
                # MMR formula
                mmr = self.lambda_param * relevance - (1 - self.lambda_param) * max_sim
                
                if mmr > best_mmr:
                    best_mmr = mmr
                    best_idx = i
            
            # Select best item
            selected.append(candidates[best_idx])
            candidates.pop(best_idx)
        
        return selected
    
    def _get_similarity(self, item_1: int, item_2: int) -> float:
        """Compute similarity between two items."""
        if self.similarity_fn is not None:
            return self.similarity_fn(item_1, item_2)
        
        if self._item_features is None:
            return 0.0
        
        idx_1 = self._item_id_to_idx.get(item_1)
        idx_2 = self._item_id_to_idx.get(item_2)
        
        if idx_1 is None or idx_2 is None:
            return 0.0
        
        vec_1 = self._item_features[idx_1]
        vec_2 = self._item_features[idx_2]
        
        # Handle sparse matrices
        if hasattr(vec_1, 'toarray'):
            vec_1 = vec_1.toarray()
        if hasattr(vec_2, 'toarray'):
            vec_2 = vec_2.toarray()
        
        vec_1 = np.asarray(vec_1).flatten()
        vec_2 = np.asarray(vec_2).flatten()
        
        # Cosine similarity
        norm_1 = np.linalg.norm(vec_1)
        norm_2 = np.linalg.norm(vec_2)
        
        if norm_1 == 0 or norm_2 == 0:
            return 0.0
        
        return float(np.dot(vec_1, vec_2) / (norm_1 * norm_2))


def promote_long_tail(
    recommendations: List[Tuple[int, float]],
    item_popularity: dict,
    boost_factor: float = 0.1,
) -> List[Tuple[int, float]]:
    """
    Boost scores of less popular items to promote long-tail discovery.
    
    Args:
        recommendations: List of (item_id, score) tuples
        item_popularity: Dict mapping item_id to popularity score (0-1)
        boost_factor: How much to boost unpopular items
        
    Returns:
        Re-scored recommendations
    """
    boosted = []
    for item_id, score in recommendations:
        popularity = item_popularity.get(item_id, 0.5)
        # Boost inversely proportional to popularity
        boost = boost_factor * (1 - popularity)
        boosted.append((item_id, score + boost))
    
    # Re-sort by boosted score
    boosted.sort(key=lambda x: x[1], reverse=True)
    return boosted


def ensure_genre_diversity(
    recommendations: List[Tuple[int, float]],
    item_genres: dict,
    max_per_genre: int = 3,
) -> List[Tuple[int, float]]:
    """
    Ensure no genre dominates the recommendation list.
    
    Args:
        recommendations: List of (item_id, score) tuples
        item_genres: Dict mapping item_id to list of genres
        max_per_genre: Maximum items per genre
        
    Returns:
        Diversified recommendations
    """
    genre_counts = {}
    diversified = []
    remaining = []
    
    for item_id, score in recommendations:
        genres = item_genres.get(item_id, [])
        
        # Check if any genre is at capacity
        at_capacity = any(
            genre_counts.get(g, 0) >= max_per_genre
            for g in genres
        )
        
        if at_capacity:
            remaining.append((item_id, score))
        else:
            diversified.append((item_id, score))
            for g in genres:
                genre_counts[g] = genre_counts.get(g, 0) + 1
    
    # Add remaining items at the end
    return diversified + remaining

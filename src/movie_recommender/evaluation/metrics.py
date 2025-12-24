"""
Evaluation Metrics
==================

Comprehensive metrics for evaluating recommendation quality.
"""

import logging
from typing import List, Tuple, Dict, Set, Optional

import numpy as np
import pandas as pd

from movie_recommender.models.base import BaseRecommender

logger = logging.getLogger(__name__)


# ============================================================================
# Rating Prediction Metrics
# ============================================================================

def rmse(predictions: List[float], actuals: List[float]) -> float:
    """
    Root Mean Square Error for rating prediction.
    
    Args:
        predictions: Predicted ratings
        actuals: Actual ratings
        
    Returns:
        RMSE value (lower is better)
    """
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    return float(np.sqrt(np.mean((predictions - actuals) ** 2)))


def mae(predictions: List[float], actuals: List[float]) -> float:
    """
    Mean Absolute Error for rating prediction.
    
    Args:
        predictions: Predicted ratings
        actuals: Actual ratings
        
    Returns:
        MAE value (lower is better)
    """
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    return float(np.mean(np.abs(predictions - actuals)))


# ============================================================================
# Ranking Metrics
# ============================================================================

def precision_at_k(
    recommended: List[int],
    relevant: Set[int],
    k: int = 10,
) -> float:
    """
    Precision@K: fraction of recommended items that are relevant.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of relevant item IDs
        k: Number of recommendations to consider
        
    Returns:
        Precision value [0, 1]
    """
    recommended_k = recommended[:k]
    if not recommended_k:
        return 0.0
    
    hits = len(set(recommended_k) & relevant)
    return hits / len(recommended_k)


def recall_at_k(
    recommended: List[int],
    relevant: Set[int],
    k: int = 10,
) -> float:
    """
    Recall@K: fraction of relevant items that were recommended.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of relevant item IDs
        k: Number of recommendations to consider
        
    Returns:
        Recall value [0, 1]
    """
    if not relevant:
        return 0.0
    
    recommended_k = recommended[:k]
    hits = len(set(recommended_k) & relevant)
    return hits / len(relevant)


def ndcg_at_k(
    recommended: List[int],
    relevant: Set[int],
    k: int = 10,
    relevance_scores: Optional[Dict[int, float]] = None,
) -> float:
    """
    Normalized Discounted Cumulative Gain at K.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of relevant item IDs
        k: Number of recommendations to consider
        relevance_scores: Optional dict of item_id -> relevance score.
                          If None, binary relevance is used.
        
    Returns:
        NDCG value [0, 1]
    """
    recommended_k = recommended[:k]
    
    # Compute DCG
    dcg = 0.0
    for i, item_id in enumerate(recommended_k):
        if relevance_scores:
            rel = relevance_scores.get(item_id, 0.0)
        else:
            rel = 1.0 if item_id in relevant else 0.0
        
        # DCG formula: rel / log2(i + 2) for 0-indexing
        dcg += rel / np.log2(i + 2)
    
    # Compute ideal DCG
    if relevance_scores:
        ideal_rels = sorted(
            [relevance_scores.get(iid, 0.0) for iid in relevant],
            reverse=True
        )[:k]
    else:
        ideal_rels = [1.0] * min(len(relevant), k)
    
    idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_rels))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def hit_rate(
    recommended: List[int],
    relevant: Set[int],
) -> float:
    """
    Hit Rate: 1 if any relevant item is in recommendations, 0 otherwise.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of relevant item IDs
        
    Returns:
        1.0 or 0.0
    """
    return 1.0 if set(recommended) & relevant else 0.0


def mrr(
    recommended: List[int],
    relevant: Set[int],
) -> float:
    """
    Mean Reciprocal Rank: 1/rank of first relevant item.
    
    Args:
        recommended: Ordered list of recommended item IDs
        relevant: Set of relevant item IDs
        
    Returns:
        MRR value [0, 1]
    """
    for i, item_id in enumerate(recommended):
        if item_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


# ============================================================================
# Beyond-Accuracy Metrics
# ============================================================================

def coverage(
    all_recommendations: List[List[int]],
    all_items: Set[int],
) -> float:
    """
    Catalog coverage: fraction of items ever recommended.
    
    Args:
        all_recommendations: List of recommendation lists for different users
        all_items: Set of all item IDs in catalog
        
    Returns:
        Coverage value [0, 1]
    """
    if not all_items:
        return 0.0
    
    recommended_items = set()
    for recs in all_recommendations:
        recommended_items.update(recs)
    
    return len(recommended_items) / len(all_items)


def diversity(
    recommended: List[int],
    item_features: np.ndarray,
    item_id_to_idx: Dict[int, int],
) -> float:
    """
    Intra-list diversity: average pairwise dissimilarity.
    
    Args:
        recommended: List of recommended item IDs
        item_features: Item feature matrix
        item_id_to_idx: Mapping from item IDs to matrix indices
        
    Returns:
        Diversity value [0, 1] (higher is more diverse)
    """
    if len(recommended) < 2:
        return 0.0
    
    # Get feature vectors
    indices = []
    for item_id in recommended:
        if item_id in item_id_to_idx:
            indices.append(item_id_to_idx[item_id])
    
    if len(indices) < 2:
        return 0.0
    
    vectors = item_features[indices]
    if hasattr(vectors, 'toarray'):
        vectors = vectors.toarray()
    
    # Compute pairwise cosine distances
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(vectors)
    
    # Average dissimilarity (excluding diagonal)
    n = len(indices)
    total_dissim = 0.0
    count = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            total_dissim += 1 - sim_matrix[i, j]
            count += 1
    
    return total_dissim / count if count > 0 else 0.0


def novelty(
    recommended: List[int],
    item_popularity: Dict[int, float],
) -> float:
    """
    Average novelty: inverse popularity of recommendations.
    
    Higher values indicate more novel/surprising recommendations.
    
    Args:
        recommended: List of recommended item IDs
        item_popularity: Dict of item_id -> popularity (0-1)
        
    Returns:
        Novelty score (higher is more novel)
    """
    if not recommended:
        return 0.0
    
    novelties = []
    for item_id in recommended:
        pop = item_popularity.get(item_id, 0.5)
        # Novelty = -log2(popularity), avoid log(0)
        if pop > 0:
            novelties.append(-np.log2(pop + 1e-10))
        else:
            novelties.append(10.0)  # High novelty for zero-popularity
    
    return float(np.mean(novelties))


def genre_diversity(
    recommended: List[int],
    item_genres: Dict[int, List[str]],
) -> float:
    """
    Genre diversity: number of unique genres in recommendations.
    
    Args:
        recommended: List of recommended item IDs
        item_genres: Dict of item_id -> list of genres
        
    Returns:
        Number of unique genres
    """
    genres = set()
    for item_id in recommended:
        item_g = item_genres.get(item_id, [])
        genres.update(item_g)
    
    return len(genres)


# ============================================================================
# Full Evaluation Pipeline
# ============================================================================

def evaluate_recommender(
    recommender: BaseRecommender,
    test_data: pd.DataFrame,
    train_data: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = 4.0,
    item_features: Optional[np.ndarray] = None,
    item_id_to_idx: Optional[Dict[int, int]] = None,
    sample_users: Optional[int] = None,
) -> Dict[str, float]:
    """
    Run comprehensive evaluation on a recommender.
    
    Args:
        recommender: Fitted recommender model
        test_data: Test set DataFrame with [user_id, item_id, rating]
        train_data: Training set DataFrame
        k: Number of recommendations to evaluate
        relevance_threshold: Rating threshold for "relevant" items
        item_features: Optional item features for diversity
        item_id_to_idx: Optional item ID to index mapping
        sample_users: Optional number of users to sample (for speed)
        
    Returns:
        Dictionary of metric names to values
    """
    logger.info(f"Evaluating recommender with k={k}...")
    
    # Get unique test users
    test_users = test_data["user_id"].unique()
    if sample_users and sample_users < len(test_users):
        test_users = np.random.choice(test_users, sample_users, replace=False)
    
    # Compute item popularity from training data
    item_counts = train_data["item_id"].value_counts()
    total = len(train_data)
    item_popularity = (item_counts / total).to_dict()
    all_items = set(train_data["item_id"].unique())
    
    # Collect metrics
    precisions = []
    recalls = []
    ndcgs = []
    hit_rates = []
    mrrs = []
    all_recommendations = []
    diversities = []
    novelties = []
    
    # Rating prediction metrics
    predictions = []
    actuals = []
    
    for user_id in test_users:
        # Get relevant items for this user (high ratings in test)
        user_test = test_data[test_data["user_id"] == user_id]
        relevant = set(
            user_test[user_test["rating"] >= relevance_threshold]["item_id"]
        )
        
        if not relevant:
            continue
        
        # Get recommendations
        try:
            recs = recommender.recommend(user_id, n=k, exclude_seen=True)
            rec_items = [item_id for item_id, _ in recs]
        except Exception as e:
            logger.warning(f"Error recommending for user {user_id}: {e}")
            continue
        
        # Ranking metrics
        precisions.append(precision_at_k(rec_items, relevant, k))
        recalls.append(recall_at_k(rec_items, relevant, k))
        ndcgs.append(ndcg_at_k(rec_items, relevant, k))
        hit_rates.append(hit_rate(rec_items, relevant))
        mrrs.append(mrr(rec_items, relevant))
        
        all_recommendations.append(rec_items)
        
        # Rating predictions for items in test set
        for _, row in user_test.iterrows():
            try:
                pred = recommender.predict(user_id, row["item_id"])
                predictions.append(pred)
                actuals.append(row["rating"])
            except Exception:
                pass
        
        # Beyond-accuracy metrics
        if item_features is not None and item_id_to_idx is not None:
            div = diversity(rec_items, item_features, item_id_to_idx)
            diversities.append(div)
        
        nov = novelty(rec_items, item_popularity)
        novelties.append(nov)
    
    # Aggregate metrics
    results = {
        "precision@k": np.mean(precisions) if precisions else 0.0,
        "recall@k": np.mean(recalls) if recalls else 0.0,
        "ndcg@k": np.mean(ndcgs) if ndcgs else 0.0,
        "hit_rate": np.mean(hit_rates) if hit_rates else 0.0,
        "mrr": np.mean(mrrs) if mrrs else 0.0,
        "coverage": coverage(all_recommendations, all_items),
        "novelty": np.mean(novelties) if novelties else 0.0,
    }
    
    if predictions and actuals:
        results["rmse"] = rmse(predictions, actuals)
        results["mae"] = mae(predictions, actuals)
    
    if diversities:
        results["diversity"] = np.mean(diversities)
    
    logger.info(f"Evaluation complete: {results}")
    return results

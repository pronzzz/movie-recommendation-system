"""
Tests for evaluation metrics.
"""

import pytest
import numpy as np

from movie_recommender.evaluation.metrics import (
    rmse,
    mae,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate,
    mrr,
    coverage,
    novelty,
)


class TestRatingMetrics:
    """Tests for rating prediction metrics."""
    
    def test_rmse_perfect(self):
        """Test RMSE with perfect predictions."""
        preds = [1.0, 2.0, 3.0, 4.0, 5.0]
        actuals = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert rmse(preds, actuals) == 0.0
    
    def test_rmse_known_value(self):
        """Test RMSE with known values."""
        preds = [2.0, 3.0, 4.0]
        actuals = [1.0, 2.0, 3.0]
        # All errors are 1.0, so RMSE = sqrt(mean(1)) = 1.0
        assert rmse(preds, actuals) == 1.0
    
    def test_mae_perfect(self):
        """Test MAE with perfect predictions."""
        preds = [1.0, 2.0, 3.0]
        actuals = [1.0, 2.0, 3.0]
        assert mae(preds, actuals) == 0.0
    
    def test_mae_known_value(self):
        """Test MAE with known values."""
        preds = [2.0, 3.0, 4.0]
        actuals = [1.0, 2.0, 3.0]
        # All errors are 1.0
        assert mae(preds, actuals) == 1.0


class TestRankingMetrics:
    """Tests for ranking metrics."""
    
    def test_precision_at_k_perfect(self):
        """Test Precision@K with all relevant."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        assert precision_at_k(recommended, relevant, k=5) == 1.0
    
    def test_precision_at_k_none(self):
        """Test Precision@K with no relevant."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {10, 11, 12}
        assert precision_at_k(recommended, relevant, k=5) == 0.0
    
    def test_precision_at_k_partial(self):
        """Test Precision@K with some relevant."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 6}  # 2 out of 5 in top-5
        assert precision_at_k(recommended, relevant, k=5) == 0.4
    
    def test_recall_at_k_perfect(self):
        """Test Recall@K retrieving all relevant."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3}
        assert recall_at_k(recommended, relevant, k=5) == 1.0
    
    def test_recall_at_k_partial(self):
        """Test Recall@K with partial retrieval."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 6, 7}  # 2 out of 4 retrieved
        assert recall_at_k(recommended, relevant, k=5) == 0.5
    
    def test_ndcg_at_k_perfect(self):
        """Test NDCG@K with perfect ranking."""
        # All relevant items at top in correct order
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3}
        # Perfect NDCG since relevant items are at positions 1, 2, 3
        assert ndcg_at_k(recommended, relevant, k=5) == 1.0
    
    def test_ndcg_at_k_none(self):
        """Test NDCG@K with no relevant items."""
        recommended = [1, 2, 3]
        relevant = set()
        assert ndcg_at_k(recommended, relevant, k=3) == 0.0
    
    def test_hit_rate_hit(self):
        """Test hit rate with a hit."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {3}
        assert hit_rate(recommended, relevant) == 1.0
    
    def test_hit_rate_miss(self):
        """Test hit rate with no hit."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {10}
        assert hit_rate(recommended, relevant) == 0.0
    
    def test_mrr_first(self):
        """Test MRR when relevant is first."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1}
        assert mrr(recommended, relevant) == 1.0
    
    def test_mrr_second(self):
        """Test MRR when relevant is second."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {2}
        assert mrr(recommended, relevant) == 0.5
    
    def test_mrr_miss(self):
        """Test MRR with no relevant item."""
        recommended = [1, 2, 3]
        relevant = {10}
        assert mrr(recommended, relevant) == 0.0


class TestBeyondAccuracyMetrics:
    """Tests for beyond-accuracy metrics."""
    
    def test_coverage_full(self):
        """Test full catalog coverage."""
        all_recommendations = [[1, 2], [3, 4], [5]]
        all_items = {1, 2, 3, 4, 5}
        assert coverage(all_recommendations, all_items) == 1.0
    
    def test_coverage_partial(self):
        """Test partial catalog coverage."""
        all_recommendations = [[1, 2], [1, 2]]  # Only 2 unique
        all_items = {1, 2, 3, 4, 5}
        assert coverage(all_recommendations, all_items) == 0.4
    
    def test_novelty_popular(self):
        """Test novelty with popular items."""
        recommended = [1, 2, 3]
        item_popularity = {1: 0.9, 2: 0.8, 3: 0.7}
        nov = novelty(recommended, item_popularity)
        # Low novelty for popular items
        assert nov > 0  # Should be positive
    
    def test_novelty_rare(self):
        """Test novelty with rare items."""
        recommended = [1, 2, 3]
        item_popularity = {1: 0.01, 2: 0.02, 3: 0.01}
        nov = novelty(recommended, item_popularity)
        # High novelty for rare items
        assert nov > 5  # -log2(0.01) ≈ 6.6

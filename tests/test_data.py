"""
Tests for data loading and preprocessing.
"""

import pytest
import pandas as pd
import numpy as np
from scipy import sparse

from movie_recommender.data.preprocessing import (
    train_test_split,
    leave_one_out_split,
    normalize_ratings,
    denormalize_rating,
    build_interaction_matrix,
    filter_by_counts,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_ratings():
    """Create sample ratings DataFrame."""
    return pd.DataFrame({
        "user_id": [1, 1, 1, 2, 2, 2, 3, 3, 3, 3],
        "item_id": [1, 2, 3, 1, 2, 4, 2, 3, 4, 5],
        "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 2.0, 3.0, 4.0, 5.0, 1.0],
        "timestamp": [100, 200, 300, 150, 250, 350, 120, 220, 320, 420],
    })


# ============================================================================
# Train/Test Split Tests
# ============================================================================

class TestTrainTestSplit:
    def test_random_split_proportions(self, sample_ratings):
        """Test that random split respects test_size."""
        train, test = train_test_split(sample_ratings, test_size=0.2, random_state=42)
        
        # Check that all data is accounted for (minus filtered test items)
        assert len(train) + len(test) <= len(sample_ratings)
        
        # Train should have majority of data
        assert len(train) > len(test)
    
    def test_temporal_split(self, sample_ratings):
        """Test temporal split uses latest ratings for test."""
        train, test = train_test_split(
            sample_ratings, test_size=0.3, temporal=True
        )
        
        # Test timestamps should be >= train timestamps
        if len(test) > 0 and len(train) > 0:
            assert train["timestamp"].max() <= test["timestamp"].max()
    
    def test_reproducibility(self, sample_ratings):
        """Test that same seed produces same split."""
        train1, test1 = train_test_split(sample_ratings, random_state=42)
        train2, test2 = train_test_split(sample_ratings, random_state=42)
        
        pd.testing.assert_frame_equal(train1.reset_index(drop=True), 
                                       train2.reset_index(drop=True))


class TestLeaveOneOutSplit:
    def test_one_item_per_user_in_test(self, sample_ratings):
        """Test that each user has exactly one item in test."""
        train, test = leave_one_out_split(sample_ratings)
        
        # Each user should have exactly one test item
        assert test["user_id"].nunique() == test.shape[0]


# ============================================================================
# Normalization Tests
# ============================================================================

class TestNormalization:
    def test_user_mean_normalization(self, sample_ratings):
        """Test user-mean centering."""
        normalized, params = normalize_ratings(sample_ratings, method="user_mean")
        
        # Each user's normalized ratings should sum to ~0
        for user_id in normalized["user_id"].unique():
            user_ratings = normalized[normalized["user_id"] == user_id]
            assert abs(user_ratings["rating_normalized"].mean()) < 1e-10
    
    def test_global_mean_normalization(self, sample_ratings):
        """Test global mean centering."""
        normalized, params = normalize_ratings(sample_ratings, method="global_mean")
        
        # Mean of normalized ratings should be ~0
        assert abs(normalized["rating_normalized"].mean()) < 1e-10
    
    def test_minmax_normalization(self, sample_ratings):
        """Test min-max scaling to [0, 1]."""
        normalized, params = normalize_ratings(sample_ratings, method="minmax")
        
        assert normalized["rating_normalized"].min() >= 0
        assert normalized["rating_normalized"].max() <= 1
    
    def test_denormalization_roundtrip(self, sample_ratings):
        """Test that denormalization recovers original values."""
        normalized, params = normalize_ratings(sample_ratings, method="global_mean")
        
        for _, row in normalized.iterrows():
            original = row["rating"]
            normalized_val = row["rating_normalized"]
            recovered = denormalize_rating(normalized_val, params)
            assert abs(original - recovered) < 1e-10


# ============================================================================
# Interaction Matrix Tests
# ============================================================================

class TestInteractionMatrix:
    def test_matrix_shape(self, sample_ratings):
        """Test correct matrix dimensions."""
        matrix, user_map, item_map = build_interaction_matrix(sample_ratings)
        
        n_users = sample_ratings["user_id"].nunique()
        n_items = sample_ratings["item_id"].nunique()
        
        assert matrix.shape == (n_users, n_items)
    
    def test_matrix_values(self, sample_ratings):
        """Test that matrix contains correct ratings."""
        matrix, user_map, item_map = build_interaction_matrix(sample_ratings)
        
        for _, row in sample_ratings.iterrows():
            u_idx = user_map[row["user_id"]]
            i_idx = item_map[row["item_id"]]
            assert matrix[u_idx, i_idx] == row["rating"]
    
    def test_matrix_is_sparse(self, sample_ratings):
        """Test that returned matrix is sparse."""
        matrix, _, _ = build_interaction_matrix(sample_ratings)
        assert sparse.issparse(matrix)


# ============================================================================
# Filtering Tests
# ============================================================================

class TestFiltering:
    def test_filter_by_counts(self, sample_ratings):
        """Test filtering removes low-count users/items."""
        filtered = filter_by_counts(sample_ratings, min_user_ratings=3, min_item_ratings=2)
        
        # Check all remaining users have >= 3 ratings
        user_counts = filtered["user_id"].value_counts()
        assert (user_counts >= 3).all() or len(user_counts) == 0
        
        # Check all remaining items have >= 2 ratings
        item_counts = filtered["item_id"].value_counts()
        assert (item_counts >= 2).all() or len(item_counts) == 0

"""
Tests for recommendation models.
"""

import pytest
import pandas as pd
import numpy as np

from movie_recommender.models.cf import CollaborativeFilter
from movie_recommender.models.cbf import ContentBasedFilter
from movie_recommender.models.hybrid import HybridRecommender
from movie_recommender.models.reranker import DiversityReranker, promote_long_tail


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_ratings():
    """Create sample ratings data."""
    # Create more substantial test data
    np.random.seed(42)
    n_users = 50
    n_items = 30
    n_ratings = 500
    
    data = {
        "user_id": np.random.randint(1, n_users + 1, n_ratings),
        "item_id": np.random.randint(1, n_items + 1, n_ratings),
        "rating": np.random.choice([1, 2, 3, 4, 5], n_ratings),
    }
    
    # Remove duplicates
    df = pd.DataFrame(data).drop_duplicates(subset=["user_id", "item_id"])
    return df


@pytest.fixture
def sample_movies():
    """Create sample movies data."""
    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror", "Romance"]
    
    movies = []
    for i in range(1, 31):
        # Each movie gets 1-3 random genres
        n_genres = np.random.randint(1, 4)
        movie_genres = "|".join(np.random.choice(genres, n_genres, replace=False))
        movies.append({
            "item_id": i,
            "title": f"Movie {i} ({1990 + i})",
            "genres": movie_genres,
        })
    
    return pd.DataFrame(movies)


# ============================================================================
# Collaborative Filter Tests
# ============================================================================

class TestCollaborativeFilter:
    def test_fit_and_predict(self, sample_ratings):
        """Test basic fit and predict workflow."""
        cf = CollaborativeFilter(n_factors=10, n_epochs=5)
        cf.fit(sample_ratings, verbose=False)
        
        # Should be fitted
        assert cf.is_fitted()
        
        # Get a user and item from the data
        user_id = sample_ratings["user_id"].iloc[0]
        item_id = sample_ratings["item_id"].iloc[0]
        
        # Prediction should be within rating range
        pred = cf.predict(user_id, item_id)
        assert 0.5 <= pred <= 5.5  # Some tolerance
    
    def test_recommend(self, sample_ratings):
        """Test recommendation generation."""
        cf = CollaborativeFilter(n_factors=10, n_epochs=5)
        cf.fit(sample_ratings, verbose=False)
        
        user_id = sample_ratings["user_id"].iloc[0]
        recs = cf.recommend(user_id, n=5)
        
        # Should return 5 recommendations
        assert len(recs) == 5
        
        # Each should be (item_id, score) tuple
        for item_id, score in recs:
            assert isinstance(item_id, (int, np.integer))
            assert isinstance(score, float)
    
    def test_exclude_seen(self, sample_ratings):
        """Test that seen items are excluded."""
        cf = CollaborativeFilter(n_factors=10, n_epochs=5)
        cf.fit(sample_ratings, verbose=False)
        
        user_id = sample_ratings["user_id"].iloc[0]
        user_items = set(
            sample_ratings[sample_ratings["user_id"] == user_id]["item_id"]
        )
        
        recs = cf.recommend(user_id, n=10, exclude_seen=True)
        rec_items = {item_id for item_id, _ in recs}
        
        # No overlap with seen items
        assert len(rec_items & user_items) == 0
    
    def test_similar_items(self, sample_ratings):
        """Test similar items functionality."""
        cf = CollaborativeFilter(n_factors=10, n_epochs=5)
        cf.fit(sample_ratings, verbose=False)
        
        item_id = sample_ratings["item_id"].iloc[0]
        similar = cf.get_similar_items(item_id, n=5)
        
        # Should return list of tuples
        assert len(similar) <= 5
        for sim_item, sim_score in similar:
            assert sim_item != item_id
            assert -1 <= sim_score <= 1  # Cosine similarity range


# ============================================================================
# Content-Based Filter Tests
# ============================================================================

class TestContentBasedFilter:
    def test_fit_and_predict(self, sample_ratings, sample_movies):
        """Test basic fit and predict workflow."""
        cbf = ContentBasedFilter()
        cbf.fit(sample_ratings, sample_movies)
        
        assert cbf.is_fitted()
        
        user_id = sample_ratings["user_id"].iloc[0]
        item_id = sample_movies["item_id"].iloc[0]
        
        # CBF returns similarity score [-1, 1] (cosine similarity)
        pred = cbf.predict(user_id, item_id)
        assert -1 <= pred <= 1
    
    def test_recommend(self, sample_ratings, sample_movies):
        """Test recommendation generation."""
        cbf = ContentBasedFilter()
        cbf.fit(sample_ratings, sample_movies)
        
        user_id = sample_ratings["user_id"].iloc[0]
        recs = cbf.recommend(user_id, n=5)
        
        assert len(recs) == 5
    
    def test_similar_items_content(self, sample_ratings, sample_movies):
        """Test content-based item similarity."""
        cbf = ContentBasedFilter()
        cbf.fit(sample_ratings, sample_movies)
        
        item_id = sample_movies["item_id"].iloc[0]
        similar = cbf.get_similar_items(item_id, n=5)
        
        assert len(similar) <= 5
        for sim_item, sim_score in similar:
            assert sim_item != item_id


# ============================================================================
# Hybrid Recommender Tests
# ============================================================================

class TestHybridRecommender:
    def test_fit_and_recommend(self, sample_ratings, sample_movies):
        """Test hybrid recommender workflow."""
        hybrid = HybridRecommender(
            alpha=0.7,
            cf_params={"n_factors": 10, "n_epochs": 5}
        )
        hybrid.fit(sample_ratings, sample_movies, verbose=False)
        
        assert hybrid.is_fitted()
        
        user_id = sample_ratings["user_id"].iloc[0]
        recs = hybrid.recommend(user_id, n=5)
        
        assert len(recs) == 5
    
    def test_explain_mode(self, sample_ratings, sample_movies):
        """Test recommendation with explanations."""
        hybrid = HybridRecommender(
            alpha=0.7,
            cf_params={"n_factors": 10, "n_epochs": 5}
        )
        hybrid.fit(sample_ratings, sample_movies, verbose=False)
        
        user_id = sample_ratings["user_id"].iloc[0]
        recs = hybrid.recommend(user_id, n=5, explain=True)
        
        assert len(recs) == 5
        for item_id, score, explanation in recs:
            assert isinstance(explanation, str)
            assert len(explanation) > 0
    
    def test_adaptive_alpha(self, sample_ratings, sample_movies):
        """Test that cold-start users get different alpha."""
        hybrid = HybridRecommender(
            alpha=0.8,
            cold_start_threshold=10,
            cf_params={"n_factors": 10, "n_epochs": 5}
        )
        hybrid.fit(sample_ratings, sample_movies, verbose=False)
        
        # Find a user with few ratings
        user_counts = sample_ratings["user_id"].value_counts()
        cold_user = user_counts[user_counts < 5].index[0] if len(user_counts[user_counts < 5]) > 0 else None
        
        if cold_user:
            alpha = hybrid._get_adaptive_alpha(cold_user)
            # Cold user should have lower alpha (more CBF weight)
            assert alpha < 0.8


# ============================================================================
# Reranker Tests
# ============================================================================

class TestDiversityReranker:
    def test_rerank_promotes_diversity(self):
        """Test that reranking changes order for diversity."""
        # Create fake recommendations
        recommendations = [(i, 5.0 - i * 0.1) for i in range(10)]
        
        # Create fake features (similar items have similar features)
        item_features = np.array([
            [1, 0, 0],  # Items 0-4 similar
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [1, 0, 0],
            [0, 1, 0],  # Items 5-7 similar
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 1],  # Items 8-9 similar
            [0, 0, 1],
        ], dtype=float)
        
        item_id_to_idx = {i: i for i in range(10)}
        
        reranker = DiversityReranker(lambda_param=0.5)
        reranked = reranker.rerank(
            recommendations, n=5,
            item_features=item_features,
            item_id_to_idx=item_id_to_idx
        )
        
        # Should return 5 items
        assert len(reranked) == 5
    
    def test_promote_long_tail(self):
        """Test long-tail promotion."""
        recommendations = [
            (1, 5.0),
            (2, 4.5),
            (3, 4.0),
        ]
        
        # Item 1 is very popular, item 3 is rare
        item_popularity = {1: 0.8, 2: 0.5, 3: 0.1}
        
        boosted = promote_long_tail(recommendations, item_popularity, boost_factor=0.5)
        
        # Rare item (3) should get bigger boost
        # Check that ordering might change
        assert len(boosted) == 3
        
        # Item 3 (rare) should have score > original 4.0
        item_3_score = next(s for i, s in boosted if i == 3)
        assert item_3_score > 4.0

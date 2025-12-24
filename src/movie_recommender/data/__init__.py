"""Data loading and preprocessing utilities."""

from movie_recommender.data.loader import MovieLensLoader
from movie_recommender.data.preprocessing import (
    train_test_split,
    normalize_ratings,
    build_interaction_matrix,
)

__all__ = [
    "MovieLensLoader",
    "train_test_split",
    "normalize_ratings", 
    "build_interaction_matrix",
]

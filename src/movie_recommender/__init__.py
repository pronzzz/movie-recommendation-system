"""
Movie Recommender System
========================

A hybrid movie recommendation engine combining Collaborative Filtering
and Content-Based Filtering for personalized, diverse, and explainable recommendations.
"""

__version__ = "0.1.0"
__author__ = "Pranav Dwivedi"

from movie_recommender.models.hybrid import HybridRecommender
from movie_recommender.models.cf import CollaborativeFilter
from movie_recommender.models.cbf import ContentBasedFilter
from movie_recommender.data.loader import MovieLensLoader

__all__ = [
    "HybridRecommender",
    "CollaborativeFilter", 
    "ContentBasedFilter",
    "MovieLensLoader",
]

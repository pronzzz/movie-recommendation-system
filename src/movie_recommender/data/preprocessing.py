"""
Data Preprocessing Utilities
=============================

Functions for preparing data for recommendation models.
"""

from typing import Tuple, Optional

import numpy as np
import pandas as pd
from scipy import sparse


def train_test_split(
    ratings: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    temporal: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split ratings into training and test sets.
    
    Args:
        ratings: DataFrame with user_id, item_id, rating columns
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility
        temporal: If True, use temporal split (latest ratings for test).
                  If False, use random split.
    
    Returns:
        Tuple of (train_df, test_df)
    """
    if temporal and "timestamp" in ratings.columns:
        # Sort by timestamp and split
        ratings_sorted = ratings.sort_values("timestamp")
        split_idx = int(len(ratings_sorted) * (1 - test_size))
        train = ratings_sorted.iloc[:split_idx].copy()
        test = ratings_sorted.iloc[split_idx:].copy()
    else:
        # Random split
        np.random.seed(random_state)
        mask = np.random.rand(len(ratings)) < (1 - test_size)
        train = ratings[mask].copy()
        test = ratings[~mask].copy()
    
    # Ensure test set only contains users/items seen in training
    train_users = set(train["user_id"])
    train_items = set(train["item_id"])
    
    test = test[
        (test["user_id"].isin(train_users)) & 
        (test["item_id"].isin(train_items))
    ].copy()
    
    return train, test


def leave_one_out_split(
    ratings: pd.DataFrame,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leave-one-out split: last interaction per user goes to test.
    
    Args:
        ratings: DataFrame with user_id, item_id, rating, timestamp columns
        random_state: Random seed for tie-breaking
        
    Returns:
        Tuple of (train_df, test_df)
    """
    np.random.seed(random_state)
    
    if "timestamp" in ratings.columns:
        # Get the last item per user based on timestamp
        test_idx = ratings.groupby("user_id")["timestamp"].idxmax()
    else:
        # Random selection of one item per user
        test_idx = ratings.groupby("user_id").apply(
            lambda x: x.sample(1, random_state=random_state).index[0]
        )
    
    test = ratings.loc[test_idx].copy()
    train = ratings.drop(test_idx).copy()
    
    return train, test


def normalize_ratings(
    ratings: pd.DataFrame,
    method: str = "user_mean",
) -> Tuple[pd.DataFrame, dict]:
    """
    Normalize ratings for better model training.
    
    Args:
        ratings: DataFrame with user_id, item_id, rating columns
        method: Normalization method:
            - "user_mean": Subtract user's mean rating
            - "global_mean": Subtract global mean
            - "minmax": Scale to [0, 1]
            - "zscore": Z-score normalization
    
    Returns:
        Tuple of (normalized_ratings, normalization_params)
    """
    ratings = ratings.copy()
    params = {"method": method}
    
    if method == "user_mean":
        user_means = ratings.groupby("user_id")["rating"].mean()
        params["user_means"] = user_means.to_dict()
        ratings["rating_normalized"] = ratings.apply(
            lambda x: x["rating"] - user_means[x["user_id"]], axis=1
        )
    elif method == "global_mean":
        global_mean = ratings["rating"].mean()
        params["global_mean"] = global_mean
        ratings["rating_normalized"] = ratings["rating"] - global_mean
    elif method == "minmax":
        min_r, max_r = ratings["rating"].min(), ratings["rating"].max()
        params["min"] = min_r
        params["max"] = max_r
        ratings["rating_normalized"] = (ratings["rating"] - min_r) / (max_r - min_r)
    elif method == "zscore":
        mean_r, std_r = ratings["rating"].mean(), ratings["rating"].std()
        params["mean"] = mean_r
        params["std"] = std_r
        ratings["rating_normalized"] = (ratings["rating"] - mean_r) / std_r
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return ratings, params


def denormalize_rating(
    rating: float,
    params: dict,
    user_id: Optional[int] = None,
) -> float:
    """
    Reverse normalization to get original rating scale.
    
    Args:
        rating: Normalized rating
        params: Normalization parameters from normalize_ratings()
        user_id: User ID (required for user_mean normalization)
    
    Returns:
        Rating in original scale
    """
    method = params["method"]
    
    if method == "user_mean":
        if user_id is None:
            raise ValueError("user_id required for user_mean denormalization")
        return rating + params["user_means"].get(user_id, 0)
    elif method == "global_mean":
        return rating + params["global_mean"]
    elif method == "minmax":
        return rating * (params["max"] - params["min"]) + params["min"]
    elif method == "zscore":
        return rating * params["std"] + params["mean"]
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def build_interaction_matrix(
    ratings: pd.DataFrame,
    user_col: str = "user_id",
    item_col: str = "item_id",
    rating_col: str = "rating",
) -> Tuple[sparse.csr_matrix, dict, dict]:
    """
    Build a sparse user-item interaction matrix.
    
    Args:
        ratings: DataFrame with user, item, rating columns
        user_col: Name of user column
        item_col: Name of item column
        rating_col: Name of rating column
    
    Returns:
        Tuple of (sparse_matrix, user_id_map, item_id_map)
        where id_maps convert original IDs to matrix indices
    """
    # Create mappings from IDs to indices
    unique_users = ratings[user_col].unique()
    unique_items = ratings[item_col].unique()
    
    user_id_map = {uid: idx for idx, uid in enumerate(unique_users)}
    item_id_map = {iid: idx for idx, iid in enumerate(unique_items)}
    
    # Build sparse matrix
    rows = ratings[user_col].map(user_id_map).values
    cols = ratings[item_col].map(item_id_map).values
    data = ratings[rating_col].values
    
    matrix = sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(unique_users), len(unique_items))
    )
    
    return matrix, user_id_map, item_id_map


def get_user_item_counts(ratings: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Get rating counts per user and per item.
    
    Useful for identifying cold-start entities.
    
    Args:
        ratings: DataFrame with user_id, item_id columns
        
    Returns:
        Tuple of (user_counts, item_counts)
    """
    user_counts = ratings["user_id"].value_counts()
    item_counts = ratings["item_id"].value_counts()
    return user_counts, item_counts


def filter_by_counts(
    ratings: pd.DataFrame,
    min_user_ratings: int = 5,
    min_item_ratings: int = 5,
) -> pd.DataFrame:
    """
    Filter out users and items with too few ratings.
    
    Args:
        ratings: DataFrame with user_id, item_id columns
        min_user_ratings: Minimum ratings per user
        min_item_ratings: Minimum ratings per item
        
    Returns:
        Filtered DataFrame
    """
    # Iteratively filter until convergence
    prev_len = -1
    filtered = ratings.copy()
    
    while len(filtered) != prev_len:
        prev_len = len(filtered)
        
        user_counts = filtered["user_id"].value_counts()
        item_counts = filtered["item_id"].value_counts()
        
        valid_users = user_counts[user_counts >= min_user_ratings].index
        valid_items = item_counts[item_counts >= min_item_ratings].index
        
        filtered = filtered[
            (filtered["user_id"].isin(valid_users)) &
            (filtered["item_id"].isin(valid_items))
        ]
    
    return filtered

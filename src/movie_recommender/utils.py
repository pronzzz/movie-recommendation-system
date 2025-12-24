"""
Utility Functions
=================

Helper functions for logging, I/O, and common operations.
"""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """
    Configure logging for the movie recommender package.
    
    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG)
        log_file: Optional path to log file
        format_string: Optional custom format string
        
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Get root logger for package
    logger = logging.getLogger("movie_recommender")
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(logging.Formatter(format_string))
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(format_string))
        logger.addHandler(file_handler)
    
    return logger


def get_project_root() -> Path:
    """Get the project root directory."""
    # Navigate up from this file to project root
    return Path(__file__).parent.parent.parent.parent


def get_data_dir() -> Path:
    """Get the data directory, creating it if needed."""
    data_dir = get_project_root() / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def format_recommendations(
    recommendations: list,
    movies_df=None,
    show_scores: bool = True,
    show_genres: bool = True,
) -> str:
    """
    Format recommendations for display.
    
    Args:
        recommendations: List of (item_id, score) or (item_id, score, explanation) tuples
        movies_df: Optional movies DataFrame for titles
        show_scores: Whether to show prediction scores
        show_genres: Whether to show genres
        
    Returns:
        Formatted string representation
    """
    lines = []
    
    for i, rec in enumerate(recommendations, 1):
        if len(rec) == 3:
            item_id, score, explanation = rec
        else:
            item_id, score = rec
            explanation = None
        
        # Get title if available
        if movies_df is not None and item_id in movies_df["item_id"].values:
            movie = movies_df[movies_df["item_id"] == item_id].iloc[0]
            title = movie.get("title", f"Movie {item_id}")
            genres = movie.get("genres", "")
        else:
            title = f"Movie {item_id}"
            genres = ""
        
        # Build line
        line = f"{i}. {title}"
        
        if show_scores:
            line += f" (score: {score:.2f})"
        
        if show_genres and genres:
            line += f" [{genres.replace('|', ', ')}]"
        
        if explanation:
            line += f"\n   → {explanation}"
        
        lines.append(line)
    
    return "\n".join(lines)

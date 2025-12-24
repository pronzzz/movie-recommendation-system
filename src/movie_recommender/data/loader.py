"""
MovieLens Dataset Loader
========================

Download and parse MovieLens datasets for training recommendation models.
"""

import os
import zipfile
import logging
from pathlib import Path
from typing import Tuple, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)


class MovieLensLoader:
    """
    Loader for MovieLens datasets from GroupLens.
    
    Supports MovieLens 100K, 1M, 10M, and 20M variants.
    Downloads and caches data locally for repeated use.
    
    Example:
        >>> loader = MovieLensLoader(variant="100k")
        >>> ratings, movies = loader.load()
        >>> print(ratings.head())
           user_id  item_id  rating  timestamp
        0        1        1     5.0  874965758
        ...
    """
    
    VARIANTS = {
        "100k": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
            "ratings_file": "ml-100k/u.data",
            "movies_file": "ml-100k/u.item",
            "ratings_sep": "\t",
            "ratings_cols": ["user_id", "item_id", "rating", "timestamp"],
            "movies_sep": "|",
            "movies_cols": ["item_id", "title", "release_date", "video_release", "imdb_url",
                           "unknown", "Action", "Adventure", "Animation", "Children",
                           "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
                           "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
                           "Sci-Fi", "Thriller", "War", "Western"],
            "encoding": "latin-1",
        },
        "1m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            "ratings_file": "ml-1m/ratings.dat",
            "movies_file": "ml-1m/movies.dat",
            "ratings_sep": "::",
            "ratings_cols": ["user_id", "item_id", "rating", "timestamp"],
            "movies_sep": "::",
            "movies_cols": ["item_id", "title", "genres"],
            "encoding": "latin-1",
        },
        "10m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-10m.zip",
            "ratings_file": "ml-10M100K/ratings.dat",
            "movies_file": "ml-10M100K/movies.dat",
            "ratings_sep": "::",
            "ratings_cols": ["user_id", "item_id", "rating", "timestamp"],
            "movies_sep": "::",
            "movies_cols": ["item_id", "title", "genres"],
            "encoding": "latin-1",
        },
        "20m": {
            "url": "https://files.grouplens.org/datasets/movielens/ml-20m.zip",
            "ratings_file": "ml-20m/ratings.csv",
            "movies_file": "ml-20m/movies.csv",
            "ratings_sep": ",",
            "ratings_cols": ["user_id", "item_id", "rating", "timestamp"],
            "movies_sep": ",",
            "movies_cols": ["item_id", "title", "genres"],
            "encoding": "utf-8",
        },
    }

    def __init__(
        self,
        variant: str = "100k",
        data_dir: Optional[str] = None,
        download: bool = True,
    ):
        """
        Initialize the MovieLens loader.
        
        Args:
            variant: Dataset variant - "100k", "1m", "10m", or "20m"
            data_dir: Directory to store downloaded data. Defaults to ./data/
            download: Whether to download data if not present
        """
        if variant not in self.VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'. Choose from: {list(self.VARIANTS.keys())}")
        
        self.variant = variant
        self.config = self.VARIANTS[variant]
        self.download = download
        
        # Set data directory
        if data_dir is None:
            self.data_dir = Path(__file__).parent.parent.parent.parent.parent / "data"
        else:
            self.data_dir = Path(data_dir)
        
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._ratings: Optional[pd.DataFrame] = None
        self._movies: Optional[pd.DataFrame] = None

    def load(self, force_reload: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load ratings and movies data.
        
        Args:
            force_reload: If True, reload from disk even if cached in memory
            
        Returns:
            Tuple of (ratings_df, movies_df)
        """
        if self._ratings is not None and self._movies is not None and not force_reload:
            return self._ratings, self._movies
        
        # Check if data exists, download if needed
        zip_path = self.data_dir / f"ml-{self.variant}.zip"
        if not zip_path.exists():
            if self.download:
                self._download_dataset(zip_path)
            else:
                raise FileNotFoundError(
                    f"Dataset not found at {zip_path}. Set download=True to fetch it."
                )
        
        # Extract if needed
        extract_dir = self.data_dir / f"ml-{self.variant}"
        if not extract_dir.exists():
            self._extract_dataset(zip_path)
        
        # Load ratings
        self._ratings = self._load_ratings()
        
        # Load movies
        self._movies = self._load_movies()
        
        logger.info(
            f"Loaded MovieLens {self.variant}: "
            f"{len(self._ratings)} ratings, {len(self._movies)} movies"
        )
        
        return self._ratings, self._movies

    def _download_dataset(self, zip_path: Path) -> None:
        """Download the dataset from GroupLens."""
        url = self.config["url"]
        logger.info(f"Downloading MovieLens {self.variant} from {url}...")
        
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get("content-length", 0))
        downloaded = 0
        
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    progress = (downloaded / total_size) * 100
                    if downloaded % (1024 * 1024) < 8192:  # Log every ~1MB
                        logger.debug(f"Download progress: {progress:.1f}%")
        
        logger.info(f"Downloaded to {zip_path}")

    def _extract_dataset(self, zip_path: Path) -> None:
        """Extract the downloaded zip file."""
        logger.info(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(self.data_dir)
        logger.info("Extraction complete")

    def _load_ratings(self) -> pd.DataFrame:
        """Load ratings data into DataFrame."""
        ratings_path = self.data_dir / self.config["ratings_file"]
        
        # Handle different file formats
        if self.variant in ["1m", "10m"]:
            # These use :: separator which pandas doesn't handle well with engine='c'
            ratings = pd.read_csv(
                ratings_path,
                sep=self.config["ratings_sep"],
                names=self.config["ratings_cols"],
                encoding=self.config["encoding"],
                engine="python",
            )
        else:
            ratings = pd.read_csv(
                ratings_path,
                sep=self.config["ratings_sep"],
                names=self.config["ratings_cols"] if self.variant != "20m" else None,
                encoding=self.config["encoding"],
                header=0 if self.variant == "20m" else None,
            )
            if self.variant == "20m":
                ratings.columns = ["user_id", "item_id", "rating", "timestamp"]
        
        return ratings

    def _load_movies(self) -> pd.DataFrame:
        """Load movies data into DataFrame with genre information."""
        movies_path = self.data_dir / self.config["movies_file"]
        
        if self.variant == "100k":
            # 100k has binary genre columns
            movies = pd.read_csv(
                movies_path,
                sep=self.config["movies_sep"],
                names=self.config["movies_cols"],
                encoding=self.config["encoding"],
            )
            # Convert binary genre columns to a genres string
            genre_cols = self.config["movies_cols"][5:]  # Skip first 5 metadata cols
            movies["genres"] = movies[genre_cols].apply(
                lambda row: "|".join([g for g, v in zip(genre_cols, row) if v == 1]),
                axis=1
            )
            # Keep only essential columns
            movies = movies[["item_id", "title", "genres"]]
            
        elif self.variant in ["1m", "10m"]:
            movies = pd.read_csv(
                movies_path,
                sep=self.config["movies_sep"],
                names=self.config["movies_cols"],
                encoding=self.config["encoding"],
                engine="python",
            )
        else:  # 20m
            movies = pd.read_csv(
                movies_path,
                sep=self.config["movies_sep"],
                encoding=self.config["encoding"],
            )
            movies.columns = ["item_id", "title", "genres"]
        
        return movies

    def get_genre_list(self) -> list:
        """Get list of all unique genres in the dataset."""
        if self._movies is None:
            self.load()
        
        all_genres = set()
        for genres in self._movies["genres"]:
            if pd.notna(genres) and genres:
                all_genres.update(genres.split("|"))
        
        return sorted(list(all_genres))

    def get_statistics(self) -> dict:
        """Get dataset statistics."""
        if self._ratings is None or self._movies is None:
            self.load()
        
        return {
            "n_users": self._ratings["user_id"].nunique(),
            "n_items": self._ratings["item_id"].nunique(),
            "n_ratings": len(self._ratings),
            "n_movies": len(self._movies),
            "rating_range": (self._ratings["rating"].min(), self._ratings["rating"].max()),
            "avg_rating": self._ratings["rating"].mean(),
            "sparsity": 1 - len(self._ratings) / (
                self._ratings["user_id"].nunique() * self._ratings["item_id"].nunique()
            ),
            "genres": self.get_genre_list(),
        }

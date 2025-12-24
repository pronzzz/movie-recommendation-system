# 🎬 Movie Recommendation System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests](https://img.shields.io/badge/tests-44%20passed-brightgreen.svg)](#testing)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A **hybrid movie recommendation engine** combining Collaborative Filtering and Content-Based Filtering to deliver personalized, diverse, and explainable recommendations. Built to address real-world challenges including cold-start, popularity bias, and lack of transparency.

---

## 📋 Table of Contents

- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick Start](#-quick-start)
- [Usage Guide](#-usage-guide)
- [Evaluation Metrics](#-evaluation-metrics)
- [Project Structure](#-project-structure)
- [Datasets](#-datasets)
- [Testing](#-testing)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Hybrid Architecture** | Combines SVD-based Collaborative Filtering + TF-IDF Content-Based Filtering |
| **Cold-Start Handling** | Adaptive blending shifts weight to content features for new users |
| **Diversity Promotion** | MMR-based re-ranking reduces popularity bias and promotes long-tail items |
| **Explainability** | Human-readable explanations for every recommendation |
| **Comprehensive Metrics** | RMSE, Precision@K, NDCG, Coverage, Diversity, Novelty |
| **Multiple Datasets** | Supports MovieLens 100K, 1M, 10M, and 20M variants |

### Challenges Addressed

This system tackles key challenges in modern recommender systems:

- **Cold-Start Problem**: New users/items lack interaction history → Content-based fallback + preference elicitation
- **Data Sparsity**: Most user-item ratings are missing → Matrix factorization handles sparse data efficiently
- **Popularity Bias**: Popular items dominate → MMR re-ranking + long-tail promotion
- **Lack of Diversity**: Recommendations too similar → Intra-list diversity optimization
- **Explainability**: Black-box models lack trust → Genre and similarity-based explanations

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Hybrid Recommender System                     │
│                                                                  │
│  ┌──────────────────┐         ┌──────────────────┐              │
│  │  Collaborative   │         │  Content-Based   │              │
│  │    Filtering     │         │    Filtering     │              │
│  │                  │         │                  │              │
│  │  SVD Matrix      │         │  TF-IDF Genres   │              │
│  │  Factorization   │         │  + User Profiles │              │
│  └────────┬─────────┘         └────────┬─────────┘              │
│           │                            │                         │
│           │     ┌──────────────┐       │                         │
│           └────►│   Adaptive   │◄──────┘                         │
│                 │   Blending   │                                 │
│                 │  (α weight)  │                                 │
│                 └──────┬───────┘                                 │
│                        │                                         │
│                 ┌──────▼───────┐                                 │
│                 │   Diversity  │                                 │
│                 │   Reranker   │                                 │
│                 │    (MMR)     │                                 │
│                 └──────┬───────┘                                 │
│                        │                                         │
│                 ┌──────▼───────┐                                 │
│                 │  Explanation │                                 │
│                 │  Generator   │                                 │
│                 └──────────────┘                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Component Details

| Component | Technology | Purpose |
|-----------|------------|---------|
| Collaborative Filter | SVD (scikit-surprise) | Learn latent user/item factors from ratings |
| Content-Based Filter | TF-IDF (scikit-learn) | Build item profiles from genres, user profiles from history |
| Hybrid Combiner | Weighted average | Blend CF and CBF scores with adaptive α |
| Diversity Reranker | MMR algorithm | Balance relevance vs. diversity in final list |
| Explanation Generator | Rule-based NLG | Generate human-readable recommendation reasons |

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Install from Source

```bash
# Clone the repository
git clone https://github.com/pronzzz/movie-recommendation-system.git
cd movie-recommendation-system

# Install dependencies
pip install numpy pandas scipy scikit-learn scikit-surprise requests

# Optional: Install development dependencies
pip install pytest pytest-cov black flake8
```

### Verify Installation

```bash
# Run tests to verify everything works
PYTHONPATH=src pytest tests/ -v
```

---

## 🎯 Quick Start

```python
from movie_recommender import MovieLensLoader, HybridRecommender

# Load MovieLens dataset (auto-downloads if needed)
loader = MovieLensLoader(variant="100k")
ratings, movies = loader.load()

# Train hybrid model
recommender = HybridRecommender(alpha=0.7)  # 70% CF, 30% CBF
recommender.fit(ratings, movies)

# Get recommendations with explanations
recs = recommender.recommend(user_id=1, n=10, explain=True)

for item_id, score, explanation in recs:
    movie = movies[movies["item_id"] == item_id].iloc[0]
    print(f"🎬 {movie['title']}")
    print(f"   Score: {score:.2f} | {explanation}\n")
```

**Sample Output:**
```
🎬 Star Wars (1977)
   Score: 4.72 | Recommended because you enjoy Sci-Fi and Action movies.

🎬 Raiders of the Lost Ark (1981)
   Score: 4.65 | Similar to 'Indiana Jones' which you rated highly.

🎬 The Matrix (1999)
   Score: 4.58 | Users with similar taste have rated this highly.
```

---

## 📖 Usage Guide

### Data Loading

```python
from movie_recommender.data import MovieLensLoader, train_test_split

# Load different dataset sizes
loader = MovieLensLoader(variant="100k")  # Options: 100k, 1m, 10m, 20m
ratings, movies = loader.load()

# Get dataset statistics
stats = loader.get_statistics()
print(f"Users: {stats['n_users']}, Movies: {stats['n_movies']}")
print(f"Ratings: {stats['n_ratings']}, Sparsity: {stats['sparsity']:.2%}")

# Split for training/testing
train_data, test_data = train_test_split(ratings, test_size=0.2)
```

### Individual Models

```python
from movie_recommender.models import CollaborativeFilter, ContentBasedFilter

# Collaborative Filtering only
cf = CollaborativeFilter(n_factors=50, n_epochs=20)
cf.fit(ratings)
cf_recs = cf.recommend(user_id=1, n=10)

# Content-Based Filtering only
cbf = ContentBasedFilter(use_genres=True)
cbf.fit(ratings, movies)
cbf_recs = cbf.recommend(user_id=1, n=10)

# Find similar items
similar = cf.get_similar_items(item_id=50, n=5)
```

### Hybrid Recommendations

```python
from movie_recommender.models import HybridRecommender

# Configure hybrid model
hybrid = HybridRecommender(
    alpha=0.7,              # CF weight (0.0 = pure CBF, 1.0 = pure CF)
    cold_start_threshold=5, # Users with fewer ratings get more CBF
    cf_params={"n_factors": 100, "n_epochs": 25},
)

hybrid.fit(train_data, movies)

# Recommendations with explanations
recs = hybrid.recommend(user_id=42, n=10, explain=True)
```

### Diversity Re-ranking

```python
from movie_recommender.models import DiversityReranker

# Get base recommendations
base_recs = recommender.recommend(user_id=1, n=50)

# Re-rank for diversity
reranker = DiversityReranker(lambda_param=0.5)  # 0=diversity, 1=relevance
diverse_recs = reranker.rerank(base_recs, n=10)
```

### Model Evaluation

```python
from movie_recommender.evaluation import evaluate_recommender

metrics = evaluate_recommender(
    recommender=hybrid,
    test_data=test_data,
    train_data=train_data,
    k=10,
    relevance_threshold=4.0,
)

print(f"RMSE: {metrics['rmse']:.3f}")
print(f"Precision@10: {metrics['precision@k']:.3f}")
print(f"NDCG@10: {metrics['ndcg@k']:.3f}")
print(f"Coverage: {metrics['coverage']:.2%}")
print(f"Novelty: {metrics['novelty']:.2f}")
```

---

## 📊 Evaluation Metrics

### Accuracy Metrics

| Metric | Description | Optimal |
|--------|-------------|---------|
| **RMSE** | Root Mean Square Error for rating prediction | Lower ↓ |
| **MAE** | Mean Absolute Error | Lower ↓ |
| **Precision@K** | Fraction of relevant items in top-K | Higher ↑ |
| **Recall@K** | Fraction of relevant items retrieved | Higher ↑ |
| **NDCG@K** | Normalized Discounted Cumulative Gain | Higher ↑ |
| **Hit Rate** | Users with at least one relevant recommendation | Higher ↑ |
| **MRR** | Mean Reciprocal Rank of first relevant item | Higher ↑ |

### Beyond-Accuracy Metrics

| Metric | Description | Purpose |
|--------|-------------|---------|
| **Coverage** | % of catalog ever recommended | Reduce filter bubbles |
| **Diversity** | Intra-list pairwise dissimilarity | Avoid repetitive lists |
| **Novelty** | Average inverse popularity | Promote long-tail discovery |

---

## 📁 Project Structure

```
movie-recommendation-system/
├── 📄 pyproject.toml          # Package metadata & dependencies
├── 📄 README.md               # This file
├── 📄 LICENSE                 # MIT License
├── 📄 CONTRIBUTING.md         # Contribution guidelines
├── 📄 GUIDE.md                # Detailed implementation guide
│
├── 📂 src/movie_recommender/  # Main package
│   ├── 📂 data/              # Data loading & preprocessing
│   │   ├── loader.py         # MovieLens dataset loader
│   │   └── preprocessing.py  # Train/test split, normalization
│   │
│   ├── 📂 models/            # Recommendation algorithms
│   │   ├── base.py           # Abstract base recommender
│   │   ├── cf.py             # Collaborative filtering (SVD)
│   │   ├── cbf.py            # Content-based filtering (TF-IDF)
│   │   ├── hybrid.py         # Hybrid combiner
│   │   └── reranker.py       # Diversity re-ranking (MMR)
│   │
│   ├── 📂 evaluation/        # Metrics & evaluation
│   │   └── metrics.py        # RMSE, Precision@K, NDCG, etc.
│   │
│   ├── 📂 explainability/    # Explanation generation
│   │   └── explanations.py   # Human-readable reasons
│   │
│   └── utils.py              # Logging, formatting helpers
│
├── 📂 tests/                  # Unit tests (44 tests)
│   ├── test_data.py          # Data layer tests
│   ├── test_models.py        # Model tests
│   └── test_evaluation.py    # Metrics tests
│
├── 📂 examples/              # Usage examples
│   └── demo_usage.py         # End-to-end demo script
│
└── 📂 data/                  # Downloaded datasets (gitignored)
```

---

## 📚 Datasets

This project uses the [MovieLens](https://grouplens.org/datasets/movielens/) datasets from GroupLens Research.

| Dataset | Users | Movies | Ratings | Size |
|---------|-------|--------|---------|------|
| MovieLens 100K | 943 | 1,682 | 100,000 | 5 MB |
| MovieLens 1M | 6,040 | 3,706 | 1,000,209 | 25 MB |
| MovieLens 10M | 69,878 | 10,677 | 10,000,054 | 265 MB |
| MovieLens 20M | 138,493 | 27,278 | 20,000,263 | 500 MB |

Datasets are automatically downloaded on first use and cached in the `data/` directory.

---

## 🧪 Testing

```bash
# Run all tests
PYTHONPATH=src pytest tests/ -v

# Run with coverage report
PYTHONPATH=src pytest tests/ --cov=src/movie_recommender --cov-report=html

# Run specific test file
PYTHONPATH=src pytest tests/test_models.py -v
```

**Test Coverage:**
- `test_data.py` - 12 tests for data loading and preprocessing
- `test_models.py` - 12 tests for CF, CBF, Hybrid, and Reranker
- `test_evaluation.py` - 20 tests for all evaluation metrics

---

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Clone and install dev dependencies
git clone https://github.com/pronzzz/movie-recommendation-system.git
cd movie-recommendation-system
pip install -e ".[dev]"

# Run linting
black src/ tests/
flake8 src/ tests/

# Run tests
pytest tests/ -v
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [GroupLens Research](https://grouplens.org/) for the MovieLens datasets
- [Surprise Library](https://surpriselib.com/) for SVD implementation
- Research papers on hybrid recommender systems and fairness in ML

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/pronzzz">pronzzz</a>
</p>

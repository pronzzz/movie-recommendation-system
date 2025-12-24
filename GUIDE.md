# Implementation Guide

A detailed technical guide for the Movie Recommendation System.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Data Layer](#data-layer)
3. [Model Architecture](#model-architecture)
4. [Evaluation Framework](#evaluation-framework)
5. [Explainability](#explainability)
6. [Advanced Usage](#advanced-usage)
7. [Performance Optimization](#performance-optimization)

---

## System Overview

This recommendation system implements a **hybrid approach** that combines the strengths of collaborative filtering (CF) and content-based filtering (CBF) to address common challenges in recommender systems.

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SVD for CF | Handles sparse matrices well, proven performance |
| TF-IDF for CBF | Simple, interpretable, effective for genre features |
| Adaptive α | Automatically adjusts for cold-start users |
| MMR reranking | Balances relevance and diversity post-hoc |

---

## Data Layer

### MovieLens Loader

The `MovieLensLoader` class handles downloading, caching, and parsing MovieLens datasets.

```python
from movie_recommender.data import MovieLensLoader

# Supported variants
loader = MovieLensLoader(variant="100k")  # Also: 1m, 10m, 20m

# Load data (downloads if needed)
ratings, movies = loader.load()

# Get statistics
stats = loader.get_statistics()
# Returns: n_users, n_items, n_ratings, sparsity, genres, etc.
```

**Data Formats:**

| Dataset | Ratings Format | Movies Format |
|---------|---------------|---------------|
| 100K | TSV (u.data) | Pipe-separated with binary genres |
| 1M, 10M | :: separated | :: separated with string genres |
| 20M | CSV | CSV with pipe-separated genres |

### Preprocessing

```python
from movie_recommender.data import train_test_split, normalize_ratings

# Random or temporal split
train, test = train_test_split(ratings, test_size=0.2, temporal=True)

# Normalization methods
normalized, params = normalize_ratings(ratings, method="user_mean")
# Methods: user_mean, global_mean, minmax, zscore
```

---

## Model Architecture

### Collaborative Filtering

Implements SVD-based matrix factorization using `scikit-surprise`.

```python
from movie_recommender.models import CollaborativeFilter

cf = CollaborativeFilter(
    n_factors=100,     # Latent dimensions
    n_epochs=20,       # Training iterations
    lr_all=0.005,      # Learning rate
    reg_all=0.02,      # L2 regularization
)
```

**How it works:**
1. Decomposes rating matrix R ≈ P × Q^T
2. P = user latent factors (n_users × n_factors)
3. Q = item latent factors (n_items × n_factors)
4. Prediction: r̂_ui = μ + b_u + b_i + p_u · q_i

### Content-Based Filtering

Uses TF-IDF on genre strings to build item and user profiles.

```python
from movie_recommender.models import ContentBasedFilter

cbf = ContentBasedFilter(
    use_genres=True,    # Use genre features
    use_title=False,    # Optionally use title words
    min_df=1,           # TF-IDF min document frequency
)
```

**How it works:**
1. Build TF-IDF vectors for each movie's genres
2. Construct user profile as weighted average of rated items
3. Weights = (rating - 3) to distinguish likes/dislikes
4. Recommend by cosine similarity to user profile

### Hybrid Combiner

Blends CF and CBF scores with adaptive weighting.

```python
from movie_recommender.models import HybridRecommender

hybrid = HybridRecommender(
    alpha=0.7,              # CF weight
    cold_start_threshold=5, # When to shift to CBF
)
```

**Adaptive α Logic:**
```python
if n_user_ratings < cold_start_threshold:
    effective_alpha = 0.2 + (n_ratings / threshold) * (alpha - 0.2)
else:
    effective_alpha = alpha
```

**Score Combination:**
```python
# CBF score scaled from [0,1] to [1,5] rating scale
cbf_scaled = 1 + cbf_score * 4
combined = alpha * cf_score + (1 - alpha) * cbf_scaled
```

### Diversity Reranker

Implements Maximal Marginal Relevance (MMR) for diversity.

```python
from movie_recommender.models import DiversityReranker

reranker = DiversityReranker(
    lambda_param=0.5,  # 0=diversity, 1=relevance
)
```

**MMR Formula:**
```
MMR(d) = λ · Relevance(d) - (1-λ) · max_s∈S Similarity(d, s)
```

Where S is the set of already-selected items.

---

## Evaluation Framework

### Available Metrics

```python
from movie_recommender.evaluation import (
    rmse, mae,                    # Rating prediction
    precision_at_k, recall_at_k,  # Ranking
    ndcg_at_k, hit_rate, mrr,     # Ranking
    coverage, diversity, novelty,  # Beyond-accuracy
)
```

### Full Evaluation Pipeline

```python
from movie_recommender.evaluation import evaluate_recommender

results = evaluate_recommender(
    recommender=model,
    test_data=test_df,
    train_data=train_df,
    k=10,
    relevance_threshold=4.0,
    sample_users=100,  # Sample for speed
)
```

**Returns:**
```python
{
    'rmse': 0.89,
    'mae': 0.71,
    'precision@k': 0.15,
    'recall@k': 0.08,
    'ndcg@k': 0.21,
    'hit_rate': 0.65,
    'mrr': 0.32,
    'coverage': 0.42,
    'novelty': 5.8,
    'diversity': 0.75,
}
```

---

## Explainability

### Explanation Generator

```python
from movie_recommender.explainability import ExplanationGenerator

generator = ExplanationGenerator(movies_df, ratings_df)

# Single explanation
explanation = generator.explain(user_id=1, item_id=50)
# "Recommended because you enjoy Sci-Fi and Action movies."

# Batch explanations
explanations = generator.explain_batch(user_id=1, item_ids=[50, 100, 150])

# User preference summary
summary = generator.get_user_preferences_summary(user_id=1)
# "Enjoys: Action, Sci-Fi, Thriller. Tends to avoid: Romance."
```

### Explanation Styles

| Style | Example |
|-------|---------|
| genre | "Recommended because you enjoy Sci-Fi movies" |
| similar | "Similar to 'The Matrix' which you rated highly" |
| collaborative | "Users with similar taste have rated this highly" |
| auto | Automatically selects best style |

---

## Advanced Usage

### Custom Model Pipeline

```python
from movie_recommender.data import MovieLensLoader, train_test_split
from movie_recommender.models import HybridRecommender, DiversityReranker
from movie_recommender.evaluation import evaluate_recommender

# Load and split
loader = MovieLensLoader(variant="1m")
ratings, movies = loader.load()
train, test = train_test_split(ratings, temporal=True)

# Train hybrid
model = HybridRecommender(alpha=0.8, cold_start_threshold=10)
model.fit(train, movies)

# Get and rerank recommendations
reranker = DiversityReranker(lambda_param=0.6)

for user_id in [1, 2, 3]:
    base_recs = model.recommend(user_id, n=50)
    diverse_recs = reranker.rerank(base_recs, n=10)
    
# Evaluate
metrics = evaluate_recommender(model, test, train, k=10)
```

### Hyperparameter Tuning

Key hyperparameters to tune:

| Parameter | Range | Effect |
|-----------|-------|--------|
| n_factors | 20-200 | More factors = more expressive |
| alpha | 0.5-0.9 | Higher = more CF |
| cold_start_threshold | 3-10 | Higher = more conservative |
| lambda_param | 0.3-0.7 | Lower = more diversity |

---

## Performance Optimization

### Speed Tips

1. **Smaller dataset for development**
   ```python
   loader = MovieLensLoader(variant="100k")  # Start small
   ```

2. **Sample users for evaluation**
   ```python
   evaluate_recommender(..., sample_users=100)
   ```

3. **Reduce latent factors**
   ```python
   cf = CollaborativeFilter(n_factors=20, n_epochs=10)
   ```

### Scalability Notes

| Dataset | Training Time | Memory |
|---------|--------------|--------|
| 100K | ~5 seconds | ~100 MB |
| 1M | ~30 seconds | ~500 MB |
| 10M | ~5 minutes | ~2 GB |
| 20M | ~15 minutes | ~4 GB |

For production with millions of users, consider:
- Approximate nearest neighbor (ANN) search
- Batch recommendation generation
- Caching frequent recommendations

---

## Future Extensions

Potential improvements (contributions welcome!):

- **Graph Neural Networks**: LightGCN for interaction graphs
- **Sequence Models**: Transformer for session-based recommendations
- **Fairness Constraints**: Fairlearn integration
- **Online Learning**: Incremental model updates
- **A/B Testing Framework**: Recommendation experiments

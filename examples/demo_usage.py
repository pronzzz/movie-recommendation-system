#!/usr/bin/env python
"""
Movie Recommender Demo
======================

End-to-end demonstration of the hybrid movie recommender system.
Downloads MovieLens 100K, trains the hybrid model, and generates recommendations.
"""

import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Run the movie recommender demo."""
    print("=" * 60)
    print("🎬 Movie Recommender System Demo")
    print("=" * 60)
    
    # Import modules
    from movie_recommender.data import MovieLensLoader, train_test_split
    from movie_recommender.models import HybridRecommender
    from movie_recommender.evaluation import evaluate_recommender
    from movie_recommender.utils import format_recommendations
    
    # Step 1: Load Data
    print("\n📥 Loading MovieLens 100K dataset...")
    loader = MovieLensLoader(variant="100k")
    ratings, movies = loader.load()
    
    stats = loader.get_statistics()
    print(f"   Users: {stats['n_users']:,}")
    print(f"   Movies: {stats['n_movies']:,}")
    print(f"   Ratings: {stats['n_ratings']:,}")
    print(f"   Sparsity: {stats['sparsity']:.2%}")
    print(f"   Rating range: {stats['rating_range']}")
    print(f"   Genres: {', '.join(stats['genres'][:5])}...")
    
    # Step 2: Train/Test Split
    print("\n✂️  Splitting data (80% train, 20% test)...")
    train_data, test_data = train_test_split(
        ratings, test_size=0.2, random_state=42
    )
    print(f"   Train: {len(train_data):,} ratings")
    print(f"   Test: {len(test_data):,} ratings")
    
    # Step 3: Train Hybrid Model
    print("\n🏋️  Training Hybrid Recommender...")
    print("   (CF: SVD with 50 factors, CBF: TF-IDF on genres)")
    
    recommender = HybridRecommender(
        alpha=0.7,  # 70% CF, 30% CBF
        cold_start_threshold=5,
        cf_params={"n_factors": 50, "n_epochs": 20},
    )
    recommender.fit(train_data, movies, verbose=False)
    print("   ✅ Training complete!")
    
    # Step 4: Generate Recommendations
    print("\n🎯 Sample Recommendations:")
    
    # Pick a few sample users
    sample_users = ratings["user_id"].unique()[:3]
    
    for user_id in sample_users:
        print(f"\n   User {user_id}:")
        
        # Get user's top-rated movies for context
        user_ratings = ratings[ratings["user_id"] == user_id].nlargest(3, "rating")
        print("   Previously enjoyed:")
        for _, row in user_ratings.iterrows():
            movie = movies[movies["item_id"] == row["item_id"]]
            if not movie.empty:
                title = movie.iloc[0]["title"]
                print(f"      ⭐ {title} ({row['rating']:.0f}/5)")
        
        # Get recommendations
        recs = recommender.recommend(user_id, n=5, explain=True)
        print("   Recommendations:")
        for item_id, score, explanation in recs:
            movie = movies[movies["item_id"] == item_id]
            if not movie.empty:
                title = movie.iloc[0]["title"]
                genres = movie.iloc[0]["genres"].replace("|", ", ")
                print(f"      → {title}")
                print(f"        [{genres}]")
                print(f"        {explanation}")
    
    # Step 5: Evaluate Model
    print("\n📊 Evaluation Metrics:")
    metrics = evaluate_recommender(
        recommender=recommender,
        test_data=test_data,
        train_data=train_data,
        k=10,
        relevance_threshold=4.0,
        sample_users=100,  # Sample for speed
    )
    
    print(f"   RMSE:        {metrics.get('rmse', 'N/A'):.3f}")
    print(f"   MAE:         {metrics.get('mae', 'N/A'):.3f}")
    print(f"   Precision@10: {metrics.get('precision@k', 0):.3f}")
    print(f"   Recall@10:    {metrics.get('recall@k', 0):.3f}")
    print(f"   NDCG@10:      {metrics.get('ndcg@k', 0):.3f}")
    print(f"   Hit Rate:     {metrics.get('hit_rate', 0):.3f}")
    print(f"   Coverage:     {metrics.get('coverage', 0):.2%}")
    print(f"   Novelty:      {metrics.get('novelty', 0):.2f}")
    
    print("\n" + "=" * 60)
    print("✅ Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()

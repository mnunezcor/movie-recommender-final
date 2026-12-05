from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CATALOG_PATH = BASE_DIR / "data" / "deploy" / "movie_catalog.csv"

# Baseline hybrid weights. Evaluate these before treating them as optimal.
KNN_WEIGHT = 0.5
CONTENT_WEIGHT = 0.5
NEGATIVE_WEIGHT = 0.5


# Load the small deployment assets once when the app imports this module.
movies = pd.read_csv(CATALOG_PATH)
knn_sim = pd.read_csv(MODEL_DIR / "knn_similarity.csv", index_col=0)
content_sim = pd.read_csv(MODEL_DIR / "content_similarity.csv", index_col=0)

knn_sim.index = knn_sim.index.astype(int)
knn_sim.columns = knn_sim.columns.astype(int)
content_sim.index = content_sim.index.astype(int)
content_sim.columns = content_sim.columns.astype(int)

# Validate matrix IDs before aligning them. Silent alignment can hide data errors.
knn_ids = set(knn_sim.index)
content_ids = set(content_sim.index)
if knn_ids != content_ids:
    raise ValueError("KNN and content similarity matrices contain different movie IDs.")

movie_ids = knn_sim.index
content_sim = content_sim.loc[movie_ids, movie_ids]
knn_sim = knn_sim.loc[movie_ids, movie_ids]

catalog_ids = set(movies["movieId"].astype(int))
if not knn_ids.issubset(catalog_ids):
    raise ValueError("Some model movie IDs are missing from the deployment catalog.")

# Precompute the weighted similarity matrix rather than rebuilding it per click.
hybrid_sim = (
    KNN_WEIGHT * knn_sim
    + CONTENT_WEIGHT * content_sim
)


def recommend_hybrid(
    liked_movies,
    disliked_movies=None,
    exclude_movies=None,
    top_n=10,
):
    """Generate ranked hybrid recommendations from positive/negative movie IDs.

    liked_movies: movie IDs the user likes
    disliked_movies: movie IDs the user dislikes
    exclude_movies: movie IDs to omit (for example, watchlist titles)
    top_n: maximum number of recommendations to return
    """
    disliked_movies = disliked_movies or []
    exclude_movies = exclude_movies or []

    valid_ids = set(movie_ids)
    liked_movies = list(set(liked_movies) & valid_ids)
    disliked_movies = list(set(disliked_movies) & valid_ids)

    # A movie cannot be both a positive and negative preference.
    liked_movies = [mid for mid in liked_movies if mid not in disliked_movies]

    if not liked_movies:
        return pd.DataFrame(columns=["movieId", "hybrid_score", "title", "genres"])

    positive_scores = hybrid_sim.loc[liked_movies].mean(axis=0)

    if disliked_movies:
        negative_scores = hybrid_sim.loc[disliked_movies].mean(axis=0)
    else:
        negative_scores = pd.Series(0.0, index=movie_ids)

    final_scores = positive_scores - NEGATIVE_WEIGHT * negative_scores

    excluded = set(liked_movies + disliked_movies + exclude_movies)
    final_scores = final_scores.drop(list(excluded), errors="ignore")

    top_movies = final_scores.nlargest(max(0, int(top_n)))

    results = pd.DataFrame({
        "movieId": top_movies.index.astype(int),
        "hybrid_score": top_movies.values,
    })

    return results.merge(
        movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left",
    )


if __name__ == "__main__":
    recommendations = recommend_hybrid(
        liked_movies=[2571, 260],
        disliked_movies=[480],
        top_n=10,
    )
    print(recommendations.to_string(index=False))

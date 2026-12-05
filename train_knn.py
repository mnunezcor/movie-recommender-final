
from pathlib import Path
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# File paths
DATA_DIR = Path("data/sample")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Parameters
K = 20

# Load sample data
movies = pd.read_csv(DATA_DIR / "movies.csv")
ratings = pd.read_csv(DATA_DIR / "ratings.csv")

# Create movie-user rating matrix
movie_user_matrix = ratings.pivot(
    index="movieId",
    columns="userId",
    values="rating"
)

# Missing values mean "not rated", not "disliked".
# Zero is used only as a computational placeholder.
matrix_filled = movie_user_matrix.fillna(0)

# Build Item-Based KNN model
knn = NearestNeighbors(
    n_neighbors=K + 1,
    metric="cosine",
    algorithm="brute"
)

knn.fit(matrix_filled)

# Find nearest neighbors for all movies
distances, indices = knn.kneighbors(matrix_filled)

# Convert neighbor results to a table
movie_ids = movie_user_matrix.index.to_numpy()
results = []

for i, movie_id in enumerate(movie_ids):
    neighbors_added = 0

    for distance, neighbor_idx in zip(
        distances[i], indices[i]
    ):
        neighbor_id = movie_ids[neighbor_idx]

        # Exclude the movie itself
        if neighbor_id == movie_id:
            continue

        results.append({
            "movieId": int(movie_id),
            "neighborId": int(neighbor_id),
            "similarity": float(1 - distance)
        })

        neighbors_added += 1

        if neighbors_added >= K:
            break

neighbors_df = pd.DataFrame(results)

# Save precomputed neighbors
output_path = MODEL_DIR / "knn_neighbors.csv"
neighbors_df.to_csv(output_path, index=False)

print("\n=== Item-Based KNN Completed ===")
print(f"Movies: {len(movie_ids):,}")
print(f"Users: {len(movie_user_matrix.columns):,}")
print(f"Neighbors per movie: {K}")
print(f"Total neighbor records: {len(neighbors_df):,}")
print(f"Saved to: {output_path}")

# Show an example using The Matrix (1999)
target_id = 2571

example = neighbors_df[
    neighbors_df["movieId"] == target_id
].merge(
    movies[["movieId", "title"]],
    left_on="neighborId",
    right_on="movieId",
    how="left",
    suffixes=("", "_matched")
)

print("\n=== KNN Recommendations for The Matrix ===")
print(
    example[["title", "similarity"]]
    .head(10)
    .to_string(index=False)
)


# Save full movie-to-movie similarity matrix for Hybrid
from sklearn.metrics.pairwise import cosine_similarity

full_similarity = cosine_similarity(matrix_filled)

similarity_matrix = pd.DataFrame(
    full_similarity,
    index=movie_user_matrix.index,
    columns=movie_user_matrix.index
)

similarity_matrix.to_csv(
    MODEL_DIR / "knn_similarity.csv"
)

print("Full KNN similarity matrix saved.")

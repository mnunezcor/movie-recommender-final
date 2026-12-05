
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MultiLabelBinarizer

# File paths
DATA_DIR = Path("data/sample")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# Parameters
K = 20
GENRE_WEIGHT = 0.5
GENOME_WEIGHT = 0.5

# 1. Load sample data
movies = pd.read_csv(DATA_DIR / "movies.csv")
genome = pd.read_csv(DATA_DIR / "genome-scores.csv")

# Ensure consistent movie order
movies = movies.sort_values("movieId").reset_index(drop=True)
movie_ids = movies["movieId"].to_numpy()

# 2. Create Genre feature matrix
genre_lists = movies["genres"].fillna("").apply(
    lambda x: [
        genre for genre in x.split("|")
        if genre and genre != "(no genres listed)"
    ]
)

mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(genre_lists)

# 3. Create Tag Genome feature matrix
genome_matrix = genome.pivot(
    index="movieId",
    columns="tagId",
    values="relevance"
)

genome_matrix = genome_matrix.reindex(movie_ids)

# Check for missing Genome data
if genome_matrix.isna().any().any():
    raise ValueError(
        "Missing Genome features for some sample movies."
    )

# 4. Calculate cosine similarity separately
genre_similarity = cosine_similarity(genre_matrix)
genome_similarity = cosine_similarity(genome_matrix)

# 5. Combine the two similarity matrices
content_similarity = (
    GENRE_WEIGHT * genre_similarity
    + GENOME_WEIGHT * genome_similarity
)

# Save full similarity matrix for Hybrid
similarity_df = pd.DataFrame(
    content_similarity,
    index=movie_ids,
    columns=movie_ids
)

similarity_df.to_csv(
    MODEL_DIR / "content_similarity.csv"
)

print("Full Content-Based similarity matrix saved.")

# 6. Find Top-K neighbors for every movie
np.fill_diagonal(content_similarity, -1)

results = []

for i, movie_id in enumerate(movie_ids):
    top_indices = np.argsort(
        content_similarity[i]
    )[::-1][:K]

    for neighbor_idx in top_indices:
        results.append({
            "movieId": int(movie_id),
            "neighborId": int(movie_ids[neighbor_idx]),
            "similarity": float(
                content_similarity[i, neighbor_idx]
            )
        })

neighbors_df = pd.DataFrame(results)

# 7. Save results
output_path = MODEL_DIR / "content_neighbors.csv"
neighbors_df.to_csv(output_path, index=False)

print("\n=== Content-Based Filtering Completed ===")
print(f"Movies: {len(movie_ids):,}")
print(f"Genre features: {genre_matrix.shape[1]}")
print(f"Genome features: {genome_matrix.shape[1]}")
print(f"Neighbors per movie: {K}")
print(f"Total neighbor records: {len(neighbors_df):,}")
print(f"Saved to: {output_path}")

# 8. Show example recommendations
target_id = 2571  # The Matrix (1999)

example = neighbors_df[
    neighbors_df["movieId"] == target_id
].merge(
    movies[["movieId", "title"]],
    left_on="neighborId",
    right_on="movieId",
    how="left"
)

print("\n=== Content-Based Recommendations for The Matrix ===")
print(
    example[["title", "similarity"]]
    .head(10)
    .to_string(index=False)
)

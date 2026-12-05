
from pathlib import Path
import numpy as np
import pandas as pd

# Load sample ratings
DATA = Path("data/sample")
ratings = pd.read_csv(DATA / "ratings.csv")

# Create user-movie interaction matrix
# 1 = user rated the movie, 0 = no rating
interaction = pd.crosstab(
    ratings["userId"],
    ratings["movieId"]
).gt(0).astype(np.int32)

# Count common users for every movie pair
overlap = interaction.T.to_numpy() @ interaction.to_numpy()

# Remove self-comparisons
n_movies = overlap.shape[0]
pair_counts = overlap[np.triu_indices(n_movies, k=1)]

print("\n=== Co-rating Overlap Check ===")
print(f"Movies: {n_movies}")
print(f"Movie pairs: {len(pair_counts):,}")

print("\n=== Common Rating Users per Movie Pair ===")
print(pd.Series(pair_counts).describe().to_string())

print("\n=== Overlap Thresholds ===")
for threshold in [1, 10, 30, 50, 100]:
    percentage = (pair_counts >= threshold).mean() * 100
    print(f"Pairs with >= {threshold} common users: {percentage:.2f}%")

# Check how many neighbors each movie has
valid_neighbors = (overlap >= 30)
np.fill_diagonal(valid_neighbors, False)

neighbors_per_movie = valid_neighbors.sum(axis=1)

print("\n=== Neighbors per Movie (>=30 common users) ===")
print(pd.Series(neighbors_per_movie).describe().to_string())
print(f"Movies with 0 valid neighbors: {(neighbors_per_movie == 0).sum()}")

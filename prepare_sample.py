
from pathlib import Path
from collections import Counter
import pandas as pd

# File paths
RAW_DIR = Path("data/raw")

# Load movie metadata
movies = pd.read_csv(RAW_DIR / "movies.csv")

# Load Tag Genome movie IDs
genome_movies = pd.read_csv(
    RAW_DIR / "genome-scores.csv",
    usecols=["movieId"]
)["movieId"].unique()

# Count ratings for each movie
rating_counts = Counter()

for chunk in pd.read_csv(
    RAW_DIR / "ratings.csv",
    usecols=["movieId"],
    chunksize=500_000
):
    rating_counts.update(chunk["movieId"].value_counts().to_dict())

# Add rating counts and Genome availability
movies["rating_count"] = (
    movies["movieId"].map(rating_counts).fillna(0).astype(int)
)

movies["has_genome"] = movies["movieId"].isin(genome_movies)

# Summary
print("\n=== MovieLens 20M Data Overview ===")
print(f"Total movies: {len(movies):,}")
print(f"Movies with Genome: {movies['has_genome'].sum():,}")
print(f"Total ratings: {sum(rating_counts.values()):,}")

# Most frequently rated movies
print("\n=== Top 10 Most Rated Movies ===")
print(
    movies.nlargest(10, "rating_count")[
        ["movieId", "title", "rating_count", "has_genome"]
    ].to_string(index=False)
)

# Genre distribution
genre_counts = (
    movies["genres"]
    .str.split("|", regex=False)
    .explode()
    .value_counts()
)

print("\n=== Genre Distribution ===")
print(genre_counts.to_string())

# Genome coverage by rating volume
print("\n=== Genome Coverage ===")
for threshold in [100, 500, 1000, 5000]:
    count = (
        (movies["rating_count"] >= threshold)
        & movies["has_genome"]
    ).sum()
    print(f"Genome movies with >= {threshold} ratings: {count:,}")

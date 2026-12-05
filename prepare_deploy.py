
from pathlib import Path
import pandas as pd

SAMPLE_DIR = Path("data/sample")
RAW_DIR = Path("data/raw")
DEPLOY_DIR = Path("data/deploy")

DEPLOY_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load selected movie metadata
movies = pd.read_csv(SAMPLE_DIR / "movies.csv")

# 2. Calculate popularity from sample ratings
ratings = pd.read_csv(
    SAMPLE_DIR / "ratings.csv",
    usecols=["movieId"]
)

popularity = (
    ratings["movieId"]
    .value_counts()
    .rename_axis("movieId")
    .reset_index(name="rating_count")
)

# 3. Load TMDb movie IDs
links = pd.read_csv(
    RAW_DIR / "links.csv",
    usecols=["movieId", "tmdbId"]
)

# 4. Combine into one movie catalog
catalog = (
    movies
    .merge(popularity, on="movieId", how="left")
    .merge(links, on="movieId", how="left")
)

catalog["rating_count"] = (
    catalog["rating_count"].fillna(0).astype(int)
)

catalog = catalog.sort_values(
    "rating_count",
    ascending=False
)

# 5. Save deployment catalog
output = DEPLOY_DIR / "movie_catalog.csv"
catalog.to_csv(output, index=False)

print("\n=== Deployment Catalog ===")
print(f"Movies: {len(catalog)}")
print(f"Movies with TMDb ID: {catalog['tmdbId'].notna().sum()}")
print(f"Saved to: {output}")
print("\nPreview:")
print(catalog.head(5).to_string(index=False))

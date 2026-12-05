
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/sample")
OUT.mkdir(parents=True, exist_ok=True)

# Initial sampling parameters
N_MOVIES = 300
MIN_RATINGS = 1000
MAX_USERS = 5000
MIN_USER_RATINGS = 5

# 1. Load movies and identify Genome-covered movies
movies = pd.read_csv(RAW / "movies.csv")

genome_ids = set(
    pd.read_csv(
        RAW / "genome-scores.csv",
        usecols=["movieId"]
    )["movieId"].unique()
)

# 2. Count historical ratings per movie
counts = pd.Series(dtype="int64")

for chunk in pd.read_csv(
    RAW / "ratings.csv",
    usecols=["movieId"],
    chunksize=500_000
):
    current = chunk["movieId"].value_counts()
    counts = counts.add(current, fill_value=0)

movies["rating_count"] = (
    movies["movieId"].map(counts).fillna(0).astype(int)
)

# 3. Find eligible movies
eligible = movies[
    (movies["movieId"].isin(genome_ids)) &
    (movies["rating_count"] >= MIN_RATINGS)
].copy()

eligible = eligible.sort_values(
    "rating_count", ascending=False
)

# 4. Select movies with genre diversity
genres = sorted({
    g
    for value in eligible["genres"]
    for g in value.split("|")
    if g != "(no genres listed)"
})

selected_ids = set()

# Reserve up to 10 movies per genre
for genre in genres:
    candidates = eligible[
        eligible["genres"].str.split("|").apply(
            lambda gs: genre in gs
        )
    ]

    for movie_id in candidates.head(10)["movieId"]:
        if len(selected_ids) < N_MOVIES:
            selected_ids.add(int(movie_id))

# Fill remaining slots with popular movies
for movie_id in eligible["movieId"]:
    if len(selected_ids) >= N_MOVIES:
        break
    selected_ids.add(int(movie_id))

sample_movies = eligible[
    eligible["movieId"].isin(selected_ids)
].copy()

# 5. Read ratings for selected movies
rating_chunks = []

for chunk in pd.read_csv(
    RAW / "ratings.csv",
    chunksize=500_000
):
    filtered = chunk[
        chunk["movieId"].isin(selected_ids)
    ]
    if not filtered.empty:
        rating_chunks.append(filtered)

ratings = pd.concat(rating_chunks, ignore_index=True)

# 6. Select active users while preserving their ratings
user_counts = ratings["userId"].value_counts()
valid_users = user_counts[
    user_counts >= MIN_USER_RATINGS
].head(MAX_USERS).index

sample_ratings = ratings[
    ratings["userId"].isin(valid_users)
].copy()

# 7. Keep movies with at least one retained rating
final_ids = set(sample_ratings["movieId"].unique())

sample_movies = sample_movies[
    sample_movies["movieId"].isin(final_ids)
]

# 8. Extract corresponding Genome features
genome_chunks = []

for chunk in pd.read_csv(
    RAW / "genome-scores.csv",
    chunksize=500_000
):
    filtered = chunk[
        chunk["movieId"].isin(final_ids)
    ]
    if not filtered.empty:
        genome_chunks.append(filtered)

sample_genome = pd.concat(
    genome_chunks, ignore_index=True
)

# 9. Save sample data
sample_movies[["movieId", "title", "genres"]].to_csv(
    OUT / "movies.csv", index=False
)

sample_ratings.to_csv(
    OUT / "ratings.csv", index=False
)

sample_genome.to_csv(
    OUT / "genome-scores.csv", index=False
)

# 10. Report results
print("\n=== Sample Dataset Created ===")
print(f"Movies: {len(sample_movies):,}")
print(f"Users: {sample_ratings['userId'].nunique():,}")
print(f"Ratings: {len(sample_ratings):,}")
print(f"Genome records: {len(sample_genome):,}")

genre_counts = (
    sample_movies["genres"]
    .str.split("|", regex=False)
    .explode()
    .value_counts()
)

print("\n=== Sample Genre Distribution ===")
print(genre_counts.to_string())

print("\n=== Ratings per Movie ===")
print(
    sample_ratings.groupby("movieId").size().describe()
)

print("\nFiles saved to:", OUT)

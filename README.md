# Cinematch — Personalized Movie Discovery

Cinematch is a Streamlit prototype that helps users discover movies based on the genres they enjoy and movies they have watched and liked. It combines item-based collaborative filtering with content-based filtering to generate a ranked list of movie recommendations. Users can then provide feedback to refine subsequent results.

> **Prototype note:** The deployed app uses a reduced, preprocessed sample of MovieLens data and precomputed similarity matrices. It is a course prototype, not a production recommendation service. Model performance has to be established through a separate evaluation; the hybrid approach is not assumed to outperform its individual components.

## Features

- Select one or more preferred genres.
- Browse a sample movie catalog and select movies the user has watched and enjoyed.
- Generate up to 10 personalized recommendations.
- Provide feedback on recommendations:
  - **Like:** adds a positive preference signal.
  - **Dislike:** adds a negative preference signal and excludes that title.
  - **Not Seen:** neutral; it does not change the preference profile or ranking.
  - **Want to Watch:** adds the title to the session watchlist and excludes it from subsequent recommendations.
- Retrieve movie posters from TMDb when an API key is configured. Recommendations remain available when poster retrieval is unavailable.

## How the recommendation system works

Cinematch uses three related components:

1. **Item-based collaborative filtering (KNN):** creates a movie-by-user ratings matrix and calculates cosine similarity between movies based on rating patterns.
2. **Content-based filtering:** represents movies using multi-hot genre features and MovieLens Tag Genome relevance scores, then calculates cosine similarity.
3. **Hybrid scoring:** combines the precomputed KNN and content similarity matrices using the current baseline weights (50% KNN and 50% content). Positive movie preferences are averaged; negative preferences are applied as a penalty. The current negative-feedback penalty weight is 0.5.

These weights are baseline settings, not empirically optimized values. The final project should compare KNN, content-based, and hybrid recommendations using a leakage-aware evaluation protocol and metrics such as Precision@10, Recall@10, and NDCG@10.

## Data

The project uses the **MovieLens 20M** dataset from GroupLens Research, including movie metadata, ratings, MovieLens-to-TMDb links, and Tag Genome relevance scores.

The prototype's sample-building script is configured to:

- select up to 300 movies with Tag Genome coverage and at least 1,000 historical ratings;
- prioritize genre diversity when selecting movies;
- retain ratings from up to 5,000 active users, requiring at least five ratings among the selected movies.

The resulting sample is not a random or fully representative sample: movie selection favors historically popular titles, and the user selection favors more active users. This can introduce popularity and activity bias.

The repository includes the small deployment catalog and precomputed similarity matrices needed to run the prototype. It does **not** include the original raw MovieLens dataset or the intermediate sample files. Obtain the dataset from the official GroupLens source and follow its terms before downloading or redistributing it. Do not commit raw MovieLens files or API credentials to a public repository.

- MovieLens dataset information: https://grouplens.org/datasets/movielens/20m/
- GroupLens Research: https://grouplens.org/
- TMDb API documentation: https://developer.themoviedb.org/docs

## Repository structure

```text
.
├── app.py                         # Streamlit user interface
├── hybrid.py                      # Hybrid recommendation function
├── posters.py                     # Optional TMDb poster retrieval
├── requirements.txt               # Python dependencies
├── .streamlit/
│   └── config.toml                # Streamlit theme
├── data/
│   └── deploy/
│       └── movie_catalog.csv      # Small catalog used by the app
├── models/
│   ├── knn_similarity.csv         # Precomputed item-based KNN similarities
│   └── content_similarity.csv     # Precomputed content similarities
├── build_sample.py                # Builds the reduced sample from raw data
├── train_knn.py                   # Trains/builds the KNN similarity matrix
├── train_content.py               # Builds content similarity matrix
├── prepare_deploy.py              # Creates the deployment movie catalog
├── prepare_sample.py              # Sample-data inspection utility
└── check_sample.py                # Co-rating overlap diagnostic
```

## Run the existing prototype locally

The following files are included in this repository copy, so you can run the app without downloading the full MovieLens dataset:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Optional: configure TMDb posters

Poster images are optional. To enable them, create `.streamlit/secrets.toml` locally:

```toml
TMDB_API_KEY = "YOUR_TMDB_API_KEY"
```

For Streamlit Community Cloud, add the same key under **App settings → Secrets**. Never commit `secrets.toml`, API keys, or other credentials. If the key is missing or the poster service is unavailable, the app should continue to provide recommendations with poster placeholders.

## Rebuild the sample and model artifacts

To regenerate the sample and precomputed artifacts, first download and extract the MovieLens 20M files into `data/raw/`. The scripts expect these files:

```text
data/raw/movies.csv
data/raw/ratings.csv
data/raw/links.csv
data/raw/genome-scores.csv
```

Then run the scripts from the repository root in this order:

```bash
python build_sample.py
python train_knn.py
python train_content.py
python prepare_deploy.py
```

`prepare_sample.py` and `check_sample.py` are diagnostic utilities and are not required to launch the already-prepared app. Rebuilding requires the raw dataset and may take additional time and memory.

## Deployment on Streamlit Community Cloud

1. Push this repository to GitHub, ensuring the deployment catalog and both model matrices are included.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. Add `TMDB_API_KEY` in the app's Secrets settings if posters are desired.
4. Deploy and test the public URL in a private/incognito browser window.

The app needs the following files at runtime:

- `data/deploy/movie_catalog.csv`
- `models/knn_similarity.csv`
- `models/content_similarity.csv`

The repository's `.gitignore` excludes raw and intermediate MovieLens data, local environments, and secrets, but intentionally does not ignore the small deployment catalog or precomputed model artifacts required by the deployed app.

## Limitations and risks

- The sample is small and biased toward popular movies and active users; results may not generalize to the full MovieLens population.
- New users and movies can suffer from cold-start limitations.
- Sparse ratings and differences in user rating habits can affect collaborative similarity.
- The 50/50 hybrid weights and negative-feedback weight are initial assumptions and require evaluation/tuning.
- Similarity scores are ranking signals, not probabilities that a user will like a movie.
- TMDb poster availability depends on an external API and network access; poster images are not required for recommendations.
- The prototype uses session state rather than persistent user accounts or long-term preference storage.

## Course project context

Cinematch demonstrates a prototype workflow from a movie-discovery business problem to a deployed machine-learning application. The final project should explain not only what works, but also the measured performance, limitations, risks, and additional work required before production use.

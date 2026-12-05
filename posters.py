from pathlib import Path

import pandas as pd
import requests
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
CATALOG_PATH = BASE_DIR / "data" / "deploy" / "movie_catalog.csv"
TMDB_API_URL = "https://api.themoviedb.org/3/movie/"
TMDB_IMAGE_URL = "https://image.tmdb.org/t/p/w342"


@st.cache_data(show_spinner=False)
def load_links():
    """Load the MovieLens-to-TMDb ID mapping from the deployment catalog."""
    catalog = pd.read_csv(CATALOG_PATH)
    if "tmdbId" not in catalog.columns:
        return {}
    return catalog.set_index("movieId")["tmdbId"].to_dict()


@st.cache_data(ttl=86400, show_spinner=False)
def get_poster_url(movie_id):
    """Return a TMDb poster URL, or None if posters are unavailable."""
    try:
        tmdb_id = load_links().get(int(movie_id))
        if pd.isna(tmdb_id):
            return None

        # Poster retrieval is optional; missing secrets must not break the app.
        api_key = st.secrets.get("TMDB_API_KEY")
        if not api_key:
            return None

        response = requests.get(
            f"{TMDB_API_URL}{int(tmdb_id)}",
            params={"api_key": api_key, "language": "en-US"},
            timeout=8,
        )
        response.raise_for_status()
        poster_path = response.json().get("poster_path")

        if poster_path:
            return f"{TMDB_IMAGE_URL}{poster_path}"

    except Exception:
        # External poster failures should never prevent recommendations.
        return None

    return None

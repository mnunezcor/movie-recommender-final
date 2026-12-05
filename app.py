from pathlib import Path
from html import escape

import pandas as pd
import streamlit as st

from hybrid import recommend_hybrid
from posters import get_poster_url


# =====================================================
# PAGE CONFIGURATION AND PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
CATALOG_PATH = BASE_DIR / "data" / "deploy" / "movie_catalog.csv"

st.set_page_config(
    page_title="Cinematch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================
# CINEMATIC THEME
# =====================================================

st.markdown(
    """
    <style>
    .stApp { background: #0E1422; color: #F4F6FC; }
    .block-container { max-width: 1160px; padding-top: 2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #F4F6FC !important; letter-spacing: -0.5px; }
    [data-testid="stCaptionContainer"] { color: #AAB4C7; }
    .brand-name { font-size: 2rem; font-weight: 850; letter-spacing: 3px; color: #FFFFFF; }
    .brand-accent { color: #86A2FF; }
    .brand-tagline { color: #AAB4C7; font-size: 1rem; margin: 3px 0 1.5rem 0; }
    .section-description { color: #AAB4C7; font-size: .96rem; margin: -.35rem 0 1.4rem 0; }
    .eyebrow { color: #91AAFF; font-size: .72rem; font-weight: 750; letter-spacing: 1.2px; text-transform: uppercase; }
    .movie-title { color: #FFFFFF; font-size: .98rem; font-weight: 750; line-height: 1.35; margin: .45rem 0 .2rem 0; }
    .movie-genres { color: #AAB4C7; font-size: .76rem; line-height: 1.45; min-height: 2.2rem; }
    [data-testid="stVerticalBlockBorderWrapper"] { background: #171F30; border: 1px solid #2C374D; border-radius: 13px; }
    .stButton > button { border-radius: 10px; min-height: 2.75rem; font-weight: 650; transition: all .15s ease; }
    .stButton > button[kind="primary"] { background: #527BF2; border: 1px solid #527BF2; color: #FFFFFF; }
    .stButton > button[kind="primary"]:hover { background: #4169DC; border-color: #4169DC; }
    [data-testid="stProgressBar"] > div > div > div > div { background: #6489FF; }
    [data-testid="stExpander"] { border-color: #344057; border-radius: 10px; }
    hr { border-color: #303B50; }
    @media (max-width: 700px) {
      .block-container { padding-left: 1rem; padding-right: 1rem; }
      .brand-name { font-size: 1.65rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# DATA
# =====================================================

@st.cache_data(show_spinner=False)
def load_movies():
    data = pd.read_csv(CATALOG_PATH)
    required = {"movieId", "title", "genres"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Movie catalog is missing columns: {sorted(missing)}")
    data["movieId"] = data["movieId"].astype(int)
    data["genres"] = data["genres"].fillna("")
    if "rating_count" not in data.columns:
        data["rating_count"] = 0
    return data


def safe_poster_url(movie_id):
    """Posters are optional; a poster service issue must not stop the app."""
    try:
        return get_poster_url(int(movie_id))
    except Exception:
        return None


def display_genres(value):
    genres = str(value or "").replace("|", " · ")
    return escape(genres) if genres else "Genres unavailable"


def render_poster(movie_id):
    poster_url = safe_poster_url(movie_id)
    if poster_url:
        st.image(poster_url, use_container_width=True)
    else:
        st.markdown(
            """<div style="background:#222D42;border-radius:9px;height:235px;
            display:flex;align-items:center;justify-content:center;color:#AAB4C7;
            font-size:2rem;">🎬</div>""",
            unsafe_allow_html=True,
        )


def clear_widget_keys(prefixes):
    for key in list(st.session_state.keys()):
        if any(key.startswith(prefix) for prefix in prefixes):
            del st.session_state[key]


def start_over():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()


def go_to_step(step):
    st.session_state.current_step = step
    st.rerun()


try:
    movies = load_movies()
except Exception as exc:
    st.error(f"Cinematch could not load its movie catalog: {exc}")
    st.stop()

popularity = movies.set_index("movieId")["rating_count"]


# =====================================================
# SESSION STATE
# =====================================================

DEFAULTS = {
    "current_step": 1,
    "saved_genres": [],
    "favorite_ids": [],
    "movie_show_count": 12,
    "recommendations": None,
    "feedback": {},
    "watchlist": [],
    "selected_likes": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# BRAND HEADER AND PROGRESS
# =====================================================

st.markdown(
    """<div class="brand-name">🎬 CINE<span class="brand-accent">MATCH</span></div>
    <div class="brand-tagline">Discover movies that match your taste.</div>""",
    unsafe_allow_html=True,
)

step_labels = ["01  Preferences", "02  Favorites", "03  For You"]
step_columns = st.columns(3, gap="small")

for step_number, label in enumerate(step_labels, start=1):
    with step_columns[step_number - 1]:
        st.button(
            label,
            key=f"step_indicator_{step_number}",
            type="primary" if step_number == st.session_state.current_step else "secondary",
            disabled=True,
            use_container_width=True,
        )

st.progress(st.session_state.current_step / 3)
st.divider()


# =====================================================
# STEP 1 — GENRE PREFERENCES
# =====================================================

if st.session_state.current_step == 1:
    st.header("What are you in the mood for?")
    st.markdown(
        '<div class="section-description">Choose the genres you enjoy. '
        'We will use them to discover movies you might love.</div>',
        unsafe_allow_html=True,
    )

    all_genres = sorted({
        genre
        for value in movies["genres"]
        for genre in str(value).split("|")
        if genre and genre != "(no genres listed)"
    })

    genre_columns = st.columns(4, gap="medium")
    selected_genres = []

    for index, genre in enumerate(all_genres):
        key = f"genre_{genre}"
        if key not in st.session_state:
            st.session_state[key] = genre in st.session_state.saved_genres
        with genre_columns[index % 4]:
            if st.checkbox(genre, key=key):
                selected_genres.append(genre)

    st.session_state.saved_genres = selected_genres
    st.divider()

    left, right = st.columns([3, 1])
    with left:
        st.caption(f"{len(selected_genres)} genre(s) selected")
    with right:
        if st.button("Continue to Favorites →", type="primary", use_container_width=True):
            if selected_genres:
                go_to_step(2)
            else:
                st.warning("Please select at least one genre to continue.")


# =====================================================
# STEP 2 — FAVORITE MOVIES
# =====================================================

elif st.session_state.current_step == 2:
    st.header("Which movies have you enjoyed?")
    st.markdown(
        '<div class="section-description">Select movies you have watched and liked. '
        'Choose a few favorites so we can understand your taste. No ratings needed.</div>',
        unsafe_allow_html=True,
    )

    selected_genres = set(st.session_state.saved_genres)
    filtered_movies = movies[
        movies["genres"].apply(
            lambda value: bool(set(str(value).split("|")) & selected_genres)
        )
    ].copy()
    filtered_movies["popularity"] = filtered_movies["movieId"].map(popularity).fillna(0)
    filtered_movies = filtered_movies.sort_values("popularity", ascending=False)

    filtered_ids = set(filtered_movies["movieId"].astype(int))
    st.session_state.favorite_ids = [
        movie_id for movie_id in st.session_state.favorite_ids
        if movie_id in filtered_ids
    ]

    # Uncheck old selections that no longer match the selected genres.
    for key in list(st.session_state.keys()):
        if key.startswith("favorite_"):
            try:
                movie_id = int(key.removeprefix("favorite_"))
                if movie_id not in filtered_ids:
                    st.session_state[key] = False
            except ValueError:
                pass

    st.caption(f"Explore {len(filtered_movies):,} available movies, ordered by sample popularity.")

    visible_movies = filtered_movies.head(st.session_state.movie_show_count)
    visible_ids = set()
    selected_visible = []
    columns = st.columns(3, gap="medium")

    for index, (_, movie) in enumerate(visible_movies.iterrows()):
        movie_id = int(movie["movieId"])
        visible_ids.add(movie_id)
        key = f"favorite_{movie_id}"
        if key not in st.session_state:
            st.session_state[key] = movie_id in st.session_state.favorite_ids

        with columns[index % 3]:
            with st.container(border=True):
                render_poster(movie_id)
                st.markdown(f'<div class="movie-title">{escape(str(movie["title"]))}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="movie-genres">{display_genres(movie["genres"])}</div>', unsafe_allow_html=True)
                if st.checkbox("I like this movie", key=key):
                    selected_visible.append(movie_id)

    selected_offscreen = [
        movie_id for movie_id in st.session_state.favorite_ids
        if movie_id not in visible_ids and movie_id in filtered_ids
    ]
    st.session_state.favorite_ids = list(dict.fromkeys(selected_offscreen + selected_visible))

    st.write(f"**{len(st.session_state.favorite_ids)} favorite movie(s) selected**")

    if st.session_state.movie_show_count < len(filtered_movies):
        if st.button("Explore More Movies ↓", use_container_width=True):
            st.session_state.movie_show_count += 12
            st.rerun()

    st.divider()
    back_col, next_col = st.columns(2)
    with back_col:
        if st.button("← Back to Preferences", use_container_width=True):
            go_to_step(1)
    with next_col:
        if st.button("Find My Recommendations →", type="primary", use_container_width=True):
            if not st.session_state.favorite_ids:
                st.warning("Please select at least one movie you enjoyed.")
            else:
                clear_widget_keys(["feedback_"])
                st.session_state.selected_likes = list(st.session_state.favorite_ids)
                st.session_state.feedback = {}
                st.session_state.watchlist = []
                with st.spinner("Finding movies that match your taste..."):
                    st.session_state.recommendations = recommend_hybrid(
                        liked_movies=st.session_state.selected_likes,
                        top_n=10,
                    )
                go_to_step(3)


# =====================================================
# STEP 3 — RECOMMENDATIONS AND FEEDBACK
# =====================================================

elif st.session_state.current_step == 3:
    st.header("Your next movie night starts here.")
    st.markdown(
        '<div class="section-description">These movies are ranked using your favorite films. '
        'Share feedback to refine your recommendations.</div>',
        unsafe_allow_html=True,
    )

    recommendations = st.session_state.recommendations

    if recommendations is None or recommendations.empty:
        st.info("We couldn't find recommendations for these selections. Try choosing different favorite movies.")
        if st.button("← Back to Favorites"):
            go_to_step(2)
    else:
        st.markdown(f"**{len(recommendations)} movies selected for you**")
        feedback_options = ["No feedback", "Like", "Dislike", "Not Seen", "Want to Watch"]
        columns = st.columns(3, gap="medium")

        for rank, (_, movie) in enumerate(recommendations.iterrows(), start=1):
            movie_id = int(movie["movieId"])
            key = f"feedback_{movie_id}"
            previous = st.session_state.feedback.get(movie_id, "No feedback")
            if key not in st.session_state:
                st.session_state[key] = previous

            with columns[(rank - 1) % 3]:
                with st.container(border=True):
                    st.markdown(f'<div class="eyebrow">Recommendation #{rank:02d}</div>', unsafe_allow_html=True)
                    render_poster(movie_id)
                    st.markdown(f'<div class="movie-title">{escape(str(movie["title"]))}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="movie-genres">{display_genres(movie["genres"])}</div>', unsafe_allow_html=True)
                    if "hybrid_score" in movie.index:
                        st.caption(f"Hybrid similarity score: {float(movie['hybrid_score']):.3f}")
                    st.selectbox("Your feedback", options=feedback_options, key=key)

        st.divider()
        back_col, refine_col, reset_col = st.columns([1, 1.5, 1])

        with back_col:
            if st.button("← Change Favorites", use_container_width=True):
                go_to_step(2)

        with refine_col:
            if st.button("Refine My Recommendations →", type="primary", use_container_width=True):
                # Persist feedback from the visible recommendation round.
                for movie_id in recommendations["movieId"]:
                    movie_id = int(movie_id)
                    choice = st.session_state[f"feedback_{movie_id}"]
                    if choice == "No feedback":
                        st.session_state.feedback.pop(movie_id, None)
                    else:
                        st.session_state.feedback[movie_id] = choice

                likes = [mid for mid, choice in st.session_state.feedback.items() if choice == "Like"]
                dislikes = [mid for mid, choice in st.session_state.feedback.items() if choice == "Dislike"]
                st.session_state.watchlist = [
                    mid for mid, choice in st.session_state.feedback.items()
                    if choice == "Want to Watch"
                ]

                combined_likes = list(dict.fromkeys(st.session_state.selected_likes + likes))
                all_likes = [mid for mid in combined_likes if mid not in dislikes]

                # Not Seen is deliberately neutral: it neither penalizes nor excludes a title.
                excluded = st.session_state.watchlist.copy()

                with st.spinner("Updating your personalized recommendations..."):
                    st.session_state.recommendations = recommend_hybrid(
                        liked_movies=all_likes,
                        disliked_movies=dislikes,
                        exclude_movies=excluded,
                        top_n=10,
                    )
                st.rerun()

        with reset_col:
            if st.button("Start Over", use_container_width=True):
                start_over()

        if st.session_state.watchlist:
            title_map = movies.set_index("movieId")["title"].to_dict()
            with st.expander(f"📌 Your Watchlist ({len(st.session_state.watchlist)})"):
                st.caption("Movies you've saved to watch later.")
                for movie_id in st.session_state.watchlist:
                    st.write(f"🎬 {title_map.get(movie_id, str(movie_id))}")


# =====================================================
# FOOTER
# =====================================================

st.divider()
st.markdown(
    """<div style="text-align:center;color:#7F8AA1;font-size:.8rem;padding:1rem 0;">
    🎬 CINEMATCH · Personalized Movie Discovery<br>
    Powered by collaborative and content-based filtering.
    </div>""",
    unsafe_allow_html=True,
)

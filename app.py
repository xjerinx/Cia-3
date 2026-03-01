import html
import re
import requests

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# Page config
# ============================================================
st.set_page_config(page_title="Anime Recommender", page_icon="🎌", layout="wide")


# ============================================================
# Theme toggle (Main app can be light/dark)
# BUT: Sidebar stays ALWAYS dark + Search bar always black
# ============================================================
dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=True)

if dark_mode:
    st.markdown(
        """
        <style>
          :root{
            --bg:#0b0f19;
            --text:#e5e7eb;
            --muted:#9ca3af;
            --border:rgba(255,255,255,.12);
          }

          .stApp{background:var(--bg); color:var(--text);}
          section[data-testid="stSidebar"]{background:#0a0e16 !important;border-right:1px solid var(--border) !important;}
          .block-container{padding-top:1.2rem;padding-bottom:2rem;}

          h1,h2,h3,h4,h5,h6{color:var(--text);}
          .stCaption,p,li{color:var(--muted);}
          a{color:#93c5fd;}

          div[data-testid="stMetric"]{
            background:rgba(17,24,39,.9);
            border:1px solid var(--border);
            border-radius:16px;
            padding:12px;
            box-shadow:0 10px 30px rgba(0,0,0,0.35);
          }

          /* ✅ Sidebar inputs always black */
          section[data-testid="stSidebar"] div[data-baseweb="input"] input{
            background-color: #111827 !important;
            color: #e5e7eb !important;
            border: 1px solid rgba(255,255,255,0.16) !important;
            border-radius: 12px !important;
          }
          section[data-testid="stSidebar"] div[data-baseweb="input"] input::placeholder{
            color: #9ca3af !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
          :root{
            --bg:#f2f6ff;
            --text:#0f172a;
            --muted:#475569;
            --border:rgba(15,23,42,.10);

            --sb-bg:#0a0e16;
            --sb-text:#e5e7eb;
            --sb-muted:#9ca3af;
            --sb-border:rgba(255,255,255,.12);
          }

          .stApp{background:var(--bg); color:var(--text);}
          .block-container{padding-top:1.2rem;padding-bottom:2rem;}

          h1,h2,h3,h4,h5,h6{color:var(--text);}
          .stCaption,p,li{color:var(--muted);}

          /* ✅ Sidebar ALWAYS dark */
          section[data-testid="stSidebar"]{
            background: var(--sb-bg) !important;
            border-right:1px solid var(--sb-border) !important;
          }
          section[data-testid="stSidebar"] *{ color: var(--sb-text) !important; }
          section[data-testid="stSidebar"] .stCaption,
          section[data-testid="stSidebar"] p,
          section[data-testid="stSidebar"] small{
            color: var(--sb-muted) !important;
          }

          /* ✅ Sidebar inputs always black */
          section[data-testid="stSidebar"] div[data-baseweb="input"] input{
            background-color: #111827 !important;
            color: #e5e7eb !important;
            border: 1px solid rgba(255,255,255,0.16) !important;
            border-radius: 12px !important;
          }
          section[data-testid="stSidebar"] div[data-baseweb="input"] input::placeholder{
            color: #9ca3af !important;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Header
# ============================================================
st.title("🎌 Anime Recommendation System + Analytics (TF-IDF)")
st.caption("Content-based recommendation using TF-IDF + Cosine Similarity on genre (plus EDA dashboard).")


# ============================================================
# DATA: Load real CSV OR generate sample
# ============================================================
def generate_sample_anime_data(n: int = 700, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = np.array(["TV", "Movie", "OVA", "ONA", "Special"])
    genre_pool = np.array(
        ["Action", "Adventure", "Comedy", "Drama", "Fantasy", "Romance", "Sci-Fi", "Slice of Life",
         "Mystery", "Horror", "Sports", "Supernatural", "Psychological", "Thriller", "Mecha"]
    )

    names = [f"Anime {i+1:04d}" for i in range(n)]
    t = rng.choice(types, size=n, p=[0.55, 0.15, 0.12, 0.10, 0.08])
    episodes = np.where(
        t == "Movie", rng.integers(1, 2, size=n),
        np.where(t == "TV", rng.integers(12, 75, size=n), rng.integers(1, 26, size=n))
    ).astype(float)

    members = (10 ** rng.normal(5.2, 0.6, size=n)).astype(int)
    members = np.clip(members, 500, 2_500_000)

    base = rng.normal(7.1, 0.7, size=n)
    pop_boost = (np.log10(members) - np.log10(members).mean()) * 0.18
    rating = np.clip(base + pop_boost, 4.0, 9.8)

    genres = []
    for _ in range(n):
        k = rng.integers(2, 5)
        g = rng.choice(genre_pool, size=k, replace=False)
        genres.append(", ".join(g.tolist()))

    df = pd.DataFrame(
        {"name": names, "genre": genres, "type": t, "episodes": episodes, "members": members.astype(float), "rating": rating.astype(float)}
    )

    for col in ["rating", "members", "episodes"]:
        mask = rng.random(n) < 0.03
        df.loc[mask, col] = np.nan

    return df


@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/anime.csv")
        df = df.dropna(subset=["name"]).copy()

        df["name"] = df["name"].astype(str).str.strip()
        df["name"] = df["name"].apply(lambda x: html.unescape(html.unescape(x)))
        df["name"] = df["name"].str.replace(r'^\s*["\']+|["\']+\s*$', "", regex=True)
        df["name"] = df["name"].apply(lambda x: re.sub(r"[\x00-\x1f\x7f-\x9f]", "", x))
        df["name"] = df["name"].str.replace(r"\s+", " ", regex=True).str.strip()

        df = df[df["name"].str.len() > 2]
        df = df.drop_duplicates(subset=["name"]).reset_index(drop=True)

        required = {"name", "genre", "type", "episodes", "members", "rating"}
        missing = sorted(list(required - set(df.columns)))
        if missing:
            st.warning(f"Your data/anime.csv is missing columns: {missing}. Using generated sample dataset instead.")
            return generate_sample_anime_data()

        df["genre"] = df["genre"].fillna("")
        df["type"] = df["type"].fillna("Unknown")
        df["episodes"] = pd.to_numeric(df["episodes"], errors="coerce")
        df["members"] = pd.to_numeric(df["members"], errors="coerce")
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        return df
    except Exception:
        st.info("data/anime.csv not found (or failed to load). Using generated sample dataset.")
        return generate_sample_anime_data()


anime = load_data()


# ============================================================
# Poster fetch (Jikan API) — cached + safe
# ============================================================
@st.cache_data(ttl=24 * 3600)
def fetch_poster(anime_name: str):
    """
    Cached for 24h to reduce API calls.
    """
    try:
        url = "https://api.jikan.moe/v4/anime"
        r = requests.get(url, params={"q": anime_name, "limit": 1}, timeout=10)
        if r.status_code != 200:
            return None, None
        data = r.json().get("data", [])
        if not data:
            return None, None
        item = data[0]
        poster = item.get("images", {}).get("jpg", {}).get("image_url")
        mal_url = item.get("url")
        return poster, mal_url
    except Exception:
        return None, None


# ============================================================
# FAST TF-IDF (no NxN matrix)
# ============================================================
@st.cache_data
def build_tfidf_matrix(genres: pd.Series):
    # max_features speeds up a lot without ruining quality
    tfidf = TfidfVectorizer(stop_words="english", max_features=6000)
    X = tfidf.fit_transform(genres)
    return X

with st.spinner("Building TF-IDF vectors…"):
    X = build_tfidf_matrix(anime["genre"])


def recommend(anime_name: str, top_n: int = 10) -> pd.DataFrame:
    matches = anime[anime["name"].str.lower() == anime_name.lower()]
    if matches.empty:
        return pd.DataFrame({"Message": ["Anime not found."]})

    idx = matches.index[0]

    # ✅ compute cosine similarity only for 1 row (fast)
    sims = cosine_similarity(X[idx], X).flatten()
    sims[idx] = -1  # ignore itself
    top_idx = np.argsort(sims)[::-1][:top_n]
    sim_vals = sims[top_idx]

    recs = anime.loc[top_idx, ["name", "genre", "type", "rating", "episodes", "members"]].copy()
    recs["similarity"] = np.round(sim_vals, 3)
    return recs.sort_values("similarity", ascending=False)


def top_trending(df: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    temp = df.copy()
    temp["rating_f"] = temp["rating"].fillna(0.0)
    temp["members_f"] = temp["members"].fillna(0.0)
    temp["trend_score"] = temp["rating_f"] * np.log10(temp["members_f"] + 1)
    temp = temp.sort_values("trend_score", ascending=False).head(n)
    temp["trend_score"] = temp["trend_score"].round(3)
    return temp[["name", "type", "rating", "members", "trend_score"]]


# ============================================================
# Session state
# ============================================================
if "selected_anime" not in st.session_state:
    st.session_state.selected_anime = None

if "clear_select" not in st.session_state:
    st.session_state.clear_select = False


def select_anime(name: str):
    st.session_state.selected_anime = name
    st.rerun()


# ============================================================
# Sidebar search (typeahead) + poster thumbnails
# ============================================================
st.sidebar.header("🔎 Search Anime (Fast Typeahead)")

if st.session_state.clear_select:
    st.session_state.anime_select = None
    st.session_state.clear_select = False

# Use only names -> lighter & faster than tuples
anime_names = anime["name"].astype(str).tolist()

chosen_name = st.sidebar.selectbox(
    "Type a few letters (no Enter needed)",
    options=anime_names,
    index=None,
    placeholder="e.g., nar / one / death ...",
    key="anime_select",
)

top_n = st.sidebar.slider("Number of recommendations", 5, 20, 10)

# ✅ Sidebar poster preview for selected
if chosen_name:
    poster_url, mal_url = fetch_poster(chosen_name)
    if poster_url:
        st.sidebar.image(poster_url, width=140)
    if mal_url:
        st.sidebar.markdown(f"[Open on MAL]({mal_url})")
    st.sidebar.button("✅ Use this anime", on_click=select_anime, args=(chosen_name,))


# ✅ Poster thumbnails (Quick Picks) — changes every reload
st.sidebar.divider()
st.sidebar.subheader("🖼️ Quick Picks (with posters)")
st.sidebar.caption("Tap a poster to select instantly. (Changes on refresh)")

# --- build a trending pool (top 300) then randomly pick 6 each reload
_pool = top_trending(anime, n=min(300, len(anime)))

# use a "fresh" seed on every reload (no caching)
seed = int(np.random.SeedSequence().entropy)
rng = np.random.default_rng(seed)

pick_n = min(6, len(_pool))
quick = _pool.sample(n=pick_n, random_state=int(rng.integers(0, 2**31 - 1)))

cols = st.sidebar.columns(3)
for i, row in enumerate(quick.itertuples(index=False)):
    name = row.name
    poster_url, _ = fetch_poster(name)
    with cols[i % 3]:
        if poster_url:
            # clickable poster card
            if st.button(" ", key=f"pick_{i}", help=name):
                select_anime(name)
            st.image(
                poster_url,
                caption=name[:20] + ("…" if len(name) > 20 else ""),
                use_container_width=True
            )
        else:
            if st.button(name, key=f"pick_text_{i}"):
                select_anime(name)


# ============================================================
# EDA filter (Dashboard only)
# ============================================================
st.sidebar.divider()
st.sidebar.subheader("📊 Dashboard / EDA filter")
st.sidebar.caption("These filters affect Dashboard tab only (NOT recommendations/search).")

type_filter = st.sidebar.multiselect(
    "Filter by type",
    sorted(anime["type"].dropna().unique()),
    default=[]
)

eda_min_rating = st.sidebar.slider("EDA Min rating", 0.0, 10.0, 0.0, 0.1)
eda_max_rating = st.sidebar.slider("EDA Max rating", 0.0, 10.0, 10.0, 0.1)
if eda_min_rating > eda_max_rating:
    eda_min_rating, eda_max_rating = eda_max_rating, eda_min_rating

eda_df = anime.copy()
if type_filter:
    eda_df = eda_df[eda_df["type"].isin(type_filter)]
eda_df = eda_df[eda_df["rating"].notna()]
eda_df = eda_df[(eda_df["rating"] >= eda_min_rating) & (eda_df["rating"] <= eda_max_rating)]


# ============================================================
# Tabs
# ============================================================
tab1, tab2 = st.tabs(["✅ Recommend", "📊 Dashboard / EDA"])


# ============================================================
# Recommend tab
# ============================================================
with tab1:
    st.subheader("🔥 Top Trending (dataset-based)")
    st.caption("Trending score = rating × log10(members + 1)")
    st.dataframe(top_trending(anime, n=10), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📌 Selected Anime + Recommendations")

    if st.session_state.selected_anime is not None:
        if st.button("❌ Clear Selected Anime", use_container_width=True):
            st.session_state.selected_anime = None
            st.session_state.clear_select = True
            st.rerun()

    if st.session_state.selected_anime is None:
        st.info("Use the sidebar typeahead search to pick an anime.")
    else:
        selected_name = st.session_state.selected_anime
        row = anime[anime["name"] == selected_name].iloc[0]

        left, right = st.columns([1, 2])

        with left:
            with st.spinner("Fetching poster…"):
                poster_url, mal_url = fetch_poster(selected_name)
            if poster_url:
                st.image(poster_url, width=260)
                if mal_url:
                    st.markdown(f"[Open on MyAnimeList]({mal_url})")
            else:
                st.info("Poster not found.")

        with right:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rating", f"{row['rating']:.2f}" if pd.notna(row["rating"]) else "N/A")
            c2.metric("Type", str(row["type"]))
            c3.metric("Episodes", int(row["episodes"]) if pd.notna(row["episodes"]) else "N/A")
            c4.metric("Members", f"{int(row['members']):,}" if pd.notna(row["members"]) else "N/A")
            st.write(f"**Genre:** {row['genre'] if row['genre'] else 'N/A'}")

        st.divider()
        st.subheader("✨ Recommendations (TF-IDF similarity)")
        with st.spinner("Generating recommendations…"):
            recs = recommend(selected_name, top_n=top_n)

        st.dataframe(
            recs,
            use_container_width=True,
            hide_index=True,
            column_config={
                "similarity": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="%.3f"
                )
            },
        )


# ============================================================
# Dashboard / EDA tab (5 cool graphs)
# ============================================================
with tab2:
    st.subheader("📊 Dashboard / EDA (Clean Advanced View)")
    st.caption(
        f"Type: {', '.join(type_filter) if type_filter else 'All'} | "
        f"Rating: {eda_min_rating:.1f} to {eda_max_rating:.1f}"
    )

    total_anime = len(eda_df)
    avg_rating = pd.to_numeric(eda_df["rating"], errors="coerce").dropna().mean()
    avg_members = pd.to_numeric(eda_df["members"], errors="coerce").dropna().mean()

    m1, m2, m3 = st.columns(3)
    m1.metric("Anime count", f"{total_anime:,}")
    m2.metric("Avg rating", f"{avg_rating:.2f}" if not np.isnan(avg_rating) else "N/A")
    m3.metric("Avg members", f"{int(avg_members):,}" if not np.isnan(avg_members) else "N/A")

    st.divider()

    st.markdown("### 1️⃣ Rating Distribution (Histogram + KDE)")
    fig1 = plt.figure(figsize=(8, 4))
    sns.histplot(pd.to_numeric(eda_df["rating"], errors="coerce").dropna(), bins=20, kde=True)
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close()

    st.divider()

    st.markdown("### 2️⃣ Average Rating by Type (Bar Chart)")
    avg_by_type = (
        eda_df.dropna(subset=["rating"])
        .groupby("type")["rating"]
        .mean()
        .sort_values(ascending=False)
    )
    fig2 = plt.figure(figsize=(8, 4))
    plt.bar(avg_by_type.index.astype(str), avg_by_type.values)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Avg Rating")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.divider()

    st.markdown("### 3️⃣ Rating vs Members (Scatter Plot, log scale)")
    temp = eda_df.dropna(subset=["rating", "members"]).copy()
    fig3 = plt.figure(figsize=(8, 4))
    plt.scatter(temp["members"], temp["rating"], alpha=0.55)
    plt.xscale("log")
    plt.xlabel("Members (log scale)")
    plt.ylabel("Rating")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

    st.divider()

    st.markdown("### 4️⃣ Correlation Heatmap")
    corr_df = eda_df[["rating", "members", "episodes"]].copy().dropna()
    if len(corr_df) >= 3:
        fig4 = plt.figure(figsize=(6, 4))
        sns.heatmap(corr_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()
    else:
        st.info("Not enough data points after filtering to compute correlation heatmap.")

    st.divider()

    st.markdown("### 5️⃣ Top 15 Genres (Bar Chart)")
    genres = (
        eda_df["genre"]
        .fillna("")
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )
    genres = genres[genres != ""]
    top_g = genres.value_counts().head(15)

    if not top_g.empty:
        fig5 = plt.figure(figsize=(8, 4))
        plt.barh(top_g.index[::-1], top_g.values[::-1])
        plt.xlabel("Count")
        plt.tight_layout()
        st.pyplot(fig5)
        plt.close()
    else:
        st.info("No genres available after filtering.")
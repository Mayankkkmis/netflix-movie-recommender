import os

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RATING_WEIGHT = 0.2  # same blend as src/recommender.py


def split_commas(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def first_three_names(text):
    return split_commas(text)[:3]


@st.cache_resource
def load_all():
    df = pd.read_csv("data/processed/netflix_with_ratings.csv")
    for col in ["title", "director", "cast", "listed_in", "description"]:
        df[col] = df[col].fillna("")

    genre_vec = TfidfVectorizer(tokenizer=split_commas, lowercase=False, token_pattern=None)
    people_vec = TfidfVectorizer(tokenizer=first_three_names, lowercase=False, token_pattern=None)
    desc_vec = TfidfVectorizer(stop_words="english", max_features=3000)

    tfidf = hstack([
        genre_vec.fit_transform(df["listed_in"]) * 2.0,
        people_vec.fit_transform(df["director"] + ", " + df["cast"]) * 0.5,
        desc_vec.fit_transform(df["description"]) * 2.0,
    ]).tocsr()

    # Embeddings were built from the same rows in the same order
    embeddings = None
    if os.path.exists("data/processed/embeddings.npy"):
        embeddings = np.load("data/processed/embeddings.npy")

    return df, tfidf, embeddings


def compute_scores(idx, model, df, tfidf, embeddings):
    if model == "TF-IDF + IMDb rating":
        similarity = cosine_similarity(tfidf[idx], tfidf).flatten()
        median = df["imdb_rating"].median()
        rating = (df["imdb_rating"].fillna(median) / 10).values
        return (1 - RATING_WEIGHT) * similarity + RATING_WEIGHT * rating

    # Sentence embeddings: vectors have length 1, so a dot product is cosine similarity
    return embeddings @ embeddings[idx]


st.set_page_config(page_title="Netflix Movie Recommender", page_icon="🎬")
st.title("Netflix Movie Recommender")
st.write("Pick a title you like and see similar titles from the Netflix catalog.")

df, tfidf, embeddings = load_all()
titles = sorted(df["title"].unique())
default = titles.index("Midnight Mass") if "Midnight Mass" in titles else 0

col1, col2 = st.columns([3, 1])
with col1:
    choice = st.selectbox("Title you like", titles, index=default)
with col2:
    n = st.slider("Number of results", 5, 20, 10)

model_options = ["TF-IDF + IMDb rating"]
if embeddings is not None:
    model_options.append("Sentence embeddings")
else:
    st.info("Embeddings not found. Run src/embeddings.py to enable the second model.")
model = st.radio("Model", model_options, horizontal=True)

idx = df.index[df["title"] == choice][0]
scores = compute_scores(idx, model, df, tfidf, embeddings)
order = [i for i in np.argsort(scores)[::-1] if i != idx][:n]

result = df.iloc[order][["title", "type", "listed_in", "release_year", "imdb_rating"]].copy()
result["score"] = scores[order].round(3)

st.subheader(f"Recommended for “{choice}”")
st.dataframe(result, hide_index=True)
st.caption(
    "TF-IDF + IMDb rating blends text similarity (genres, cast, director, plot) with IMDb ratings. "
    "Sentence embeddings compare meaning of the plot and genres only."
)
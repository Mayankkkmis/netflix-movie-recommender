import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/processed/netflix_with_ratings.csv")
for col in ["title", "director", "cast", "listed_in", "description"]:
    df[col] = df[col].fillna("")

# Titles with no IMDb match get the median rating, so they aren't unfairly ranked
median_rating = df["imdb_rating"].median()
rating_score = (df["imdb_rating"].fillna(median_rating) / 10).values


def split_commas(text):
    return [item.strip() for item in text.split(",") if item.strip()]


def first_three_names(text):
    return split_commas(text)[:3]


genre_vec = TfidfVectorizer(tokenizer=split_commas, lowercase=False, token_pattern=None)
people_vec = TfidfVectorizer(tokenizer=first_three_names, lowercase=False, token_pattern=None)
desc_vec = TfidfVectorizer(stop_words="english", max_features=3000)

genre_matrix = genre_vec.fit_transform(df["listed_in"])
people_matrix = people_vec.fit_transform(df["director"] + ", " + df["cast"])
desc_matrix = desc_vec.fit_transform(df["description"])

combined = hstack([genre_matrix * 2.0, people_matrix * 0.5, desc_matrix * 2.0]).tocsr()


def recommend(title, n=10, rating_weight=0.2):
    matches = df.index[df["title"].str.lower() == title.lower()]
    if len(matches) == 0:
        print("Title not found:", title)
        return None

    idx = matches[0]
    similarity = cosine_similarity(combined[idx], combined).flatten()

    # Blend: 80% content similarity, 20% IMDb rating (by default)
    final = (1 - rating_weight) * similarity + rating_weight * rating_score

    order = [i for i in np.argsort(final)[::-1] if i != idx][:n]

    result = df.iloc[order][["title", "type", "listed_in", "imdb_rating"]].copy()
    result["score"] = final[order].round(3)
    return result


if __name__ == "__main__":
    print(recommend("Midnight Mass"))
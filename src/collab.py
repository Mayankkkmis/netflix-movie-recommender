import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

base = "data/raw/ml-latest-small/"
ratings = pd.read_csv(base + "ratings.csv")
movies = pd.read_csv(base + "movies.csv")

# Hold out 20% of ratings for testing
train, test = train_test_split(ratings, test_size=0.2, random_state=42)

user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()
user_index = {u: i for i, u in enumerate(user_ids)}
movie_index = {m: i for i, m in enumerate(movie_ids)}

# Subtract each user's average rating, so generous and harsh raters are comparable
train = train.copy()
train["centered"] = train["rating"] - train.groupby("userId")["rating"].transform("mean")


def to_matrix(df, values):
    rows = df["userId"].map(user_index).values
    cols = df["movieId"].map(movie_index).values
    return csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(movie_ids)))


train_matrix = to_matrix(train, train["centered"].values)
seen = to_matrix(train, np.ones(len(train))).toarray() > 0

# Factor the matrix into 50 hidden taste patterns
U, s, Vt = svds(train_matrix, k=50)
svd_scores = (U * s) @ Vt

# Baseline: the same most-rated movies for everyone
popularity = train.groupby("movieId").size().reindex(movie_ids, fill_value=0).values
baseline_scores = np.tile(popularity, (len(user_ids), 1)).astype(float)

# Relevant = movies the user rated 4 or higher in the test set
relevant = test[test["rating"] >= 4].groupby("userId")["movieId"].apply(set).to_dict()


def precision_at_10(scores):
    precisions = []
    for user, liked in relevant.items():
        u = user_index[user]
        row = scores[u].copy()
        row[seen[u]] = -np.inf  # never recommend movies already in training
        top = np.argsort(row)[::-1][:10]
        recommended = {movie_ids[i] for i in top}
        precisions.append(len(recommended & liked) / 10)
    return np.mean(precisions)


print("Users evaluated:", len(relevant))
print("Popularity baseline precision@10:", round(precision_at_10(baseline_scores), 3))
print("SVD precision@10:", round(precision_at_10(svd_scores), 3))

# Show SVD recommendations for one user
title_lookup = movies.set_index("movieId")["title"]
user = 1
row = svd_scores[user_index[user]].copy()
row[seen[user_index[user]]] = -np.inf
top = np.argsort(row)[::-1][:10]
print("\nTop 10 SVD recommendations for user", user)
for i in top:
    print(" -", title_lookup.get(movie_ids[i], "unknown"))
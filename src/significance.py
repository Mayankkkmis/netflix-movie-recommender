import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

base = "data/raw/ml-latest-small/"
ratings = pd.read_csv(base + "ratings.csv")
train, test = train_test_split(ratings, test_size=0.2, random_state=42)

user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()
user_index = {u: i for i, u in enumerate(user_ids)}
movie_index = {m: i for i, m in enumerate(movie_ids)}
shape = (len(user_ids), len(movie_ids))

tr = train.copy()
tr["centered"] = tr["rating"] - tr.groupby("userId")["rating"].transform("mean")
rows = tr["userId"].map(user_index).values
cols = tr["movieId"].map(movie_index).values
matrix = csr_matrix((tr["centered"].values, (rows, cols)), shape=shape)
seen = csr_matrix((np.ones(len(tr)), (rows, cols)), shape=shape).toarray() > 0

# The same model settings as the final test run in tune_svd.py
U, s, Vt = svds(matrix, k=20)
svd_scores = (U * s) @ Vt
popularity = tr.groupby("movieId").size().reindex(movie_ids, fill_value=0).values
baseline_scores = np.tile(popularity, (len(user_ids), 1)).astype(float)

relevant = test[test["rating"] >= 4].groupby("userId")["movieId"].apply(set).to_dict()


def per_user_precision(scores):
    result = {}
    for user, liked in relevant.items():
        u = user_index[user]
        row = scores[u].copy()
        row[seen[u]] = -np.inf
        top = np.argsort(row)[::-1][:10]
        recommended = {movie_ids[i] for i in top}
        result[user] = len(recommended & liked) / 10
    return result


svd_p = per_user_precision(svd_scores)
base_p = per_user_precision(baseline_scores)
diffs = np.array([svd_p[u] - base_p[u] for u in relevant])

# Resample users with replacement 2000 times and recompute the average difference
rng = np.random.default_rng(0)
boot_means = [rng.choice(diffs, size=len(diffs), replace=True).mean() for _ in range(2000)]
low, high = np.percentile(boot_means, [2.5, 97.5])

print("Users:", len(diffs))
print("Average difference (SVD - baseline):", round(diffs.mean(), 4))
print("95% confidence interval:", round(low, 4), "to", round(high, 4))
print("Share of resamples where SVD wins:", round(np.mean(np.array(boot_means) > 0), 3))
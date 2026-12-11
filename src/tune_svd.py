import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.model_selection import train_test_split

base = "data/raw/ml-latest-small/"
ratings = pd.read_csv(base + "ratings.csv")

# Same test split as collab.py, so the results are comparable
train_full, test = train_test_split(ratings, test_size=0.2, random_state=42)
# A validation split taken from the training data, used only to choose k
train, valid = train_test_split(train_full, test_size=0.2, random_state=42)

user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()
user_index = {u: i for i, u in enumerate(user_ids)}
movie_index = {m: i for i, m in enumerate(movie_ids)}


def to_matrix(df, values):
    rows = df["userId"].map(user_index).values
    cols = df["movieId"].map(movie_index).values
    return csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(movie_ids)))


def prepare(train_df):
    tr = train_df.copy()
    tr["centered"] = tr["rating"] - tr.groupby("userId")["rating"].transform("mean")
    matrix = to_matrix(tr, tr["centered"].values)
    seen = to_matrix(tr, np.ones(len(tr))).toarray() > 0
    return matrix, seen, tr


def svd_scores(matrix, k):
    U, s, Vt = svds(matrix, k=k)
    return (U * s) @ Vt


def relevant_sets(df):
    return df[df["rating"] >= 4].groupby("userId")["movieId"].apply(set).to_dict()


def precision_at_10(scores, seen, relevant):
    precisions = []
    for user, liked in relevant.items():
        u = user_index[user]
        row = scores[u].copy()
        row[seen[u]] = -np.inf
        top = np.argsort(row)[::-1][:10]
        recommended = {movie_ids[i] for i in top}
        precisions.append(len(recommended & liked) / 10)
    return float(np.mean(precisions))


# Step 1: choose the number of factors on the validation set
matrix, seen, _ = prepare(train)
valid_relevant = relevant_sets(valid)

print("Validation results (used to choose k):")
best_k, best_score = None, -1.0
for k in [10, 20, 50, 100]:
    score = precision_at_10(svd_scores(matrix, k), seen, valid_relevant)
    print(f"  k={k}: precision@10 = {score:.3f}")
    if score > best_score:
        best_k, best_score = k, score

print(f"\nBest k on validation: {best_k}")

# Step 2: retrain on all training data and score once on the test set
matrix, seen, tr_full = prepare(train_full)
test_relevant = relevant_sets(test)
popularity = tr_full.groupby("movieId").size().reindex(movie_ids, fill_value=0).values
baseline = np.tile(popularity, (len(user_ids), 1)).astype(float)

print("\nTest results:")
print("Users evaluated:", len(test_relevant))
print("Popularity baseline precision@10:", round(precision_at_10(baseline, seen, test_relevant), 3))
print(f"SVD (k={best_k}) precision@10:", round(precision_at_10(svd_scores(matrix, best_k), seen, test_relevant), 3))
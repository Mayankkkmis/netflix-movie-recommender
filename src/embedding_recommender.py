import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/netflix_titles.csv")
embeddings = np.load("data/processed/embeddings.npy")

# Each vector has length 1, so the dot product equals cosine similarity
def recommend(title, n=10):
    matches = df.index[df["title"].str.lower() == title.lower()]
    if len(matches) == 0:
        print("Title not found:", title)
        return None

    idx = matches[0]
    scores = embeddings @ embeddings[idx]
    order = [i for i in np.argsort(scores)[::-1] if i != idx][:n]

    result = df.iloc[order][["title", "type", "listed_in"]].copy()
    result["score"] = scores[order].round(3)
    return result


if __name__ == "__main__":
    print(recommend("Midnight Mass"))
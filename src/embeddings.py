import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/raw/netflix_titles.csv")
df["description"] = df["description"].fillna("")
df["listed_in"] = df["listed_in"].fillna("")

# Genres plus plot, so the meaning covers both
df["text"] = df["listed_in"] + ". " + df["description"]

model = SentenceTransformer("all-MiniLM-L6-v2")

# normalize_embeddings=True makes each vector length 1,
# so a dot product between two vectors equals their cosine similarity
embeddings = model.encode(
    df["text"].tolist(),
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)

np.save("data/processed/embeddings.npy", embeddings)
print("Saved embeddings with shape:", embeddings.shape)
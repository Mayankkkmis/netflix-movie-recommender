import pandas as pd

df = pd.read_csv("data/raw/netflix_titles.csv")
df["listed_in"] = df["listed_in"].fillna("")

# Split "Dramas, Comedies" into ["Dramas", "Comedies"]
genre_lists = df["listed_in"].str.split(", ")

# explode() gives each genre its own row
genres = genre_lists.explode().str.strip()

print("Top 10 genres:")
print(genres.value_counts().head(10))
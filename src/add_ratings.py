import pandas as pd

netflix = pd.read_csv("data/raw/netflix_titles.csv")
netflix["match_title"] = netflix["title"].str.lower().str.strip()

# Load only the columns we need. This file is large, so it may take a minute.
basics = pd.read_csv(
    "data/raw/title.basics.tsv.gz",
    sep="\t",
    usecols=["tconst", "titleType", "primaryTitle", "startYear"],
    dtype=str,
    na_values="\\N",
)

# Keep only movies and TV series
basics = basics[basics["titleType"].isin(["movie", "tvSeries", "tvMiniSeries"])].copy()
basics["match_title"] = basics["primaryTitle"].str.lower().str.strip()
basics = basics.dropna(subset=["startYear"])
basics["release_year"] = basics["startYear"].astype(int)

ratings = pd.read_csv("data/raw/title.ratings.tsv.gz", sep="\t")
basics = basics.merge(ratings, on="tconst", how="inner")

# When several IMDb entries share a title and year, keep the most-voted one
basics = basics.sort_values("numVotes", ascending=False)
basics = basics.drop_duplicates(["match_title", "release_year"])

merged = netflix.merge(
    basics[["match_title", "release_year", "averageRating", "numVotes"]],
    on=["match_title", "release_year"],
    how="left",
)
merged = merged.rename(columns={"averageRating": "imdb_rating", "numVotes": "imdb_votes"})

merged.to_csv("data/processed/netflix_with_ratings.csv", index=False)

print("Total titles:", len(merged))
print("Matched with an IMDb rating:", merged["imdb_rating"].notna().sum())
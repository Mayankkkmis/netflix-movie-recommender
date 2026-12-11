import sqlite3
import pandas as pd

df = pd.read_csv("data/raw/netflix_titles.csv")

# Replace missing text with empty strings so later steps don't break
text_columns = ["director", "cast", "country", "listed_in", "description"]
for col in text_columns:
    df[col] = df[col].fillna("")

conn = sqlite3.connect("data/netflix.db")
df.to_sql("titles", conn, if_exists="replace", index=False)
conn.close()

print("Saved", len(df), "rows to data/netflix.db")
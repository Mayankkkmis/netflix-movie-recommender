import sqlite3
import pandas as pd

conn = sqlite3.connect("data/netflix.db")

with open("sql/queries.sql", encoding="utf-8") as f:
    script = f.read()

# Split the file into individual queries, ignoring empty pieces
queries = [q.strip() for q in script.split(";") if q.strip()]

for i, query in enumerate(queries, start=1):
    # Remove comment lines before running the query
    lines = [line for line in query.splitlines() if not line.strip().startswith("--")]
    clean = "\n".join(lines)
    print(f"\n--- Query {i} ---")
    print(pd.read_sql_query(clean, conn))

conn.close()
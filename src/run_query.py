import sqlite3
import pandas as pd

conn = sqlite3.connect("data/netflix.db")

query = """
SELECT type, COUNT(*) AS total
FROM titles
GROUP BY type
ORDER BY total DESC;
"""

print(pd.read_sql_query(query, conn))
conn.close()
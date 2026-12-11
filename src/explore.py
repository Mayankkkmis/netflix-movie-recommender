import pandas as pd

df = pd.read_csv("data/raw/netflix_titles.csv")

print("Shape (rows, columns):", df.shape)
print()
print(df.head())
print()
print("Missing values per column:")
print(df.isnull().sum())
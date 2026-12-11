import pandas as pd

movies = pd.DataFrame({
    "title": ["Inception", "Interstellar", "Titanic"],
    "genre": ["Sci-Fi", "Sci-Fi", "Romance"],
    "rating": [8.8, 8.7, 7.9],
})

print(movies)
print("Average rating:", movies["rating"].mean())
-- Query 1: how many titles per type
SELECT type, COUNT(*) AS total
FROM titles
GROUP BY type
ORDER BY total DESC;

-- Query 2: number of titles released each year, newest first (top 10)
SELECT release_year, COUNT(*) AS total
FROM titles
GROUP BY release_year
ORDER BY release_year DESC
LIMIT 10;

-- Query 3: titles per country (top 10, skipping empty values)
SELECT country, COUNT(*) AS total
FROM titles
WHERE country <> ''
GROUP BY country
ORDER BY total DESC
LIMIT 10;
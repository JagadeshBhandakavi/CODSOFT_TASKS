# Task 4 — Recommendation system

Suggests movies a user may like. Two methods run side by side, plus a
hit-rate check that compares them.

## Run

```bash
python recommender.py --demo
python recommender.py --movie "Inception"
python recommender.py --user U03
python recommender.py --user U07 --top 8
```

## Method 1 — content-based filtering

Each movie is a TF-IDF vector of its genres (weighted twice) and keywords.
Cosine similarity between two vectors gives a score from 0 to 1. Ask for
movies similar to "Inception" and you get other mind-bending science fiction.

## Method 2 — collaborative filtering

Item-item cosine similarity over the user-rating matrix. A prediction for a
movie the user has not seen is the mean-centred, similarity-weighted average
of their other ratings.

## Data

- `movies.csv` — 30 real films with genres and keywords.
- Ratings — 12 simulated users with fixed genre tastes, a rating bias toward
  their favourite genres, a little noise and a fixed random seed. Every run
  gives the same numbers. Swap in real ratings by editing `build_ratings()`.

## The check

`--demo` hides one well-liked movie (rating 4 or 5) from every user, asks both
methods for a top-5 list, and counts how often the hidden film comes back.
The last run gave 92% for collaborative filtering and 17% for content-based
filtering. Run it yourself to see the current numbers.

#!/usr/bin/env python3
"""CodSoft Artificial Intelligence internship - Task 4.

Recommendation system with two methods.

1. Content-based filtering
   Each movie becomes a TF-IDF vector of its genres and keywords. Cosine
   similarity finds movies that "look like" the one you liked.

2. Collaborative filtering
   Users rate movies 1-5. Item-item cosine similarity on those rating vectors
   predicts what a user would give to a movie they have not seen.

The ratings in this demo come from 12 simulated users with fixed genre
preferences and a fixed random seed, so every run gives the same numbers.

Run:
    python recommender.py --movie "Inception"
    python recommender.py --user U03
    python recommender.py --demo          # both methods plus a hit-rate check
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).with_name("movies.csv")

USER_PREFERENCES = {
    "U01": ["Action", "Sci-Fi"],
    "U02": ["Romance", "Drama"],
    "U03": ["Horror", "Thriller"],
    "U04": ["Animation", "Family"],
    "U05": ["Crime", "Drama"],
    "U06": ["Comedy", "Romance"],
    "U07": ["Sci-Fi", "Drama"],
    "U08": ["Action", "Thriller"],
    "U09": ["Animation", "Adventure"],
    "U10": ["Crime", "Thriller"],
    "U11": ["Comedy", "Animation"],
    "U12": ["Drama", "Romance"],
}


# -- data ----------------------------------------------------------------

def load_movies(path: Path = DATA) -> list[dict]:
    movies = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            movies.append({
                "id": int(row["id"]),
                "title": row["title"],
                "year": int(row["year"]),
                "genres": row["genres"].split("|"),
                "keywords": row["keywords"].split("|"),
            })
    return movies


def build_ratings(movies: list[dict], seed: int = 7) -> dict[str, dict[int, int]]:
    """Simulate ratings: users like their favourite genres and rate those higher."""
    rng = random.Random(seed)
    ratings: dict[str, dict[int, int]] = {}
    for user, liked in USER_PREFERENCES.items():
        picks = rng.sample(movies, 14)
        ratings[user] = {}
        for movie in picks:
            base = 4.5 if set(movie["genres"]) & set(liked) else 2.5
            score = base + rng.gauss(0, 0.6)
            ratings[user][movie["id"]] = max(1, min(5, round(score)))
    return ratings


# -- content-based filtering ---------------------------------------------

def _tokens(movie: dict) -> list[str]:
    # genres count twice: they describe a movie better than a single keyword
    return [g.lower() for g in movie["genres"]] * 2 + [k.lower() for k in movie["keywords"]]


def build_tfidf(movies: list[dict]) -> list[dict[str, float]]:
    docs = [_tokens(m) for m in movies]
    df: dict[str, int] = defaultdict(int)
    for doc in docs:
        for token in set(doc):
            df[token] += 1
    total = len(docs)
    vectors = []
    for doc in docs:
        counts: dict[str, int] = defaultdict(int)
        for token in doc:
            counts[token] += 1
        vector = {t: c * (math.log((1 + total) / (1 + df[t])) + 1) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        vectors.append({t: v / norm for t, v in vector.items()})
    return vectors


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(token, 0.0) for token, value in a.items())


class ContentBased:
    def __init__(self, movies: list[dict]) -> None:
        self.movies = movies
        self.vectors = build_tfidf(movies)

    def similar_to(self, title: str, k: int = 5) -> list[tuple[dict, float]]:
        index = self._find(title)
        scored = [
            (movie, cosine(self.vectors[index], self.vectors[i]))
            for i, movie in enumerate(self.movies) if i != index
        ]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def for_user(self, likes: list[int], k: int = 5) -> list[tuple[dict, float]]:
        """Build a profile from rated movies, then rank the rest."""
        profile: dict[str, float] = defaultdict(float)
        liked = [i for i, movie in enumerate(self.movies) if movie["id"] in likes]
        for i in liked:
            for token, value in self.vectors[i].items():
                profile[token] += value / len(liked)
        scored = [
            (movie, cosine(dict(profile), self.vectors[i]))
            for i, movie in enumerate(self.movies) if movie["id"] not in likes
        ]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]

    def _find(self, title: str) -> int:
        title = title.lower()
        for i, movie in enumerate(self.movies):
            if title in movie["title"].lower():
                return i
        raise SystemExit(f"No movie matches '{title}'.")


# -- collaborative filtering ---------------------------------------------

class CollaborativeFiltering:
    def __init__(self, movies: list[dict], ratings: dict[str, dict[int, int]]) -> None:
        self.movies = movies
        self.ratings = ratings
        self.by_id = {m["id"]: m for m in movies}
        self.means = {user: sum(r.values()) / len(r) for user, r in ratings.items()}
        self.similarity = self._item_similarity()

    def _item_similarity(self) -> dict[tuple[int, int], float]:
        users = list(self.ratings)
        sim: dict[tuple[int, int], float] = {}
        for movie in self.movies:
            for other in self.movies:
                if other["id"] <= movie["id"]:
                    continue
                a = [self.ratings[u].get(movie["id"], 0) - self.means[u] for u in users]
                b = [self.ratings[u].get(other["id"], 0) - self.means[u] for u in users]
                denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
                sim[(movie["id"], other["id"])] = sum(x * y for x, y in zip(a, b)) / denom if denom else 0.0
        return sim

    def _sim(self, a: int, b: int) -> float:
        if a == b:
            return 1.0
        return self.similarity.get((a, b), self.similarity.get((b, a), 0.0))

    def predict(self, user: str, movie_id: int) -> float:
        rated = self.ratings[user]
        mean = self.means[user]
        numerator = denominator = 0.0
        for other_id, score in rated.items():
            sim = self._sim(movie_id, other_id)
            if sim <= 0:
                continue
            numerator += sim * (score - mean)
            denominator += abs(sim)
        if denominator == 0:
            return mean
        return max(1.0, min(5.0, mean + numerator / denominator))

    def recommend(self, user: str, k: int = 5) -> list[tuple[dict, float]]:
        seen = set(self.ratings[user])
        scored = [
            (movie, self.predict(user, movie["id"]))
            for movie in self.movies if movie["id"] not in seen
        ]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]


# -- evaluation ----------------------------------------------------------

def hit_rate_at_k(cf: CollaborativeFiltering, cb: ContentBased, k: int = 5, seed: int = 11) -> dict:
    """Hide one good rating (>=4) per user, recommend k movies, count hits."""
    rng = random.Random(seed)
    cf_hits = cb_hits = total = 0
    for user, user_ratings in cf.ratings.items():
        liked = [mid for mid, score in user_ratings.items() if score >= 4]
        if not liked:
            continue
        hidden = rng.choice(liked)
        seen = list(user_ratings)
        total += 1

        saved = dict(user_ratings)
        del cf.ratings[user][hidden]
        top_cf = [m["id"] for m, _ in cf.recommend(user, k)]
        cf.ratings[user] = saved
        cf_hits += hidden in top_cf

        seen_without_hidden = [mid for mid in seen if mid != hidden]
        top_cb = [m["id"] for m, _ in cb.for_user(seen_without_hidden, k)]
        cb_hits += hidden in top_cb
    return {
        "users": total,
        "k": k,
        "collaborative": round(cf_hits / total, 3) if total else 0.0,
        "content": round(cb_hits / total, 3) if total else 0.0,
    }


# -- output --------------------------------------------------------------

def print_list(header: str, items: list[tuple[dict, float]], score_label: str) -> None:
    print(header)
    if not items:
        print("  (nothing to show)")
        return
    for rank, (movie, score) in enumerate(items, start=1):
        genres = ", ".join(movie["genres"])
        print(f"  {rank}. {movie['title']} ({movie['year']}) [{genres}]  "
              f"{score_label}={score:.2f}")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="Recommendation system (CodSoft Task 4).")
    parser.add_argument("--movie", help="show movies similar to this title")
    parser.add_argument("--user", help="show recommendations for a user, e.g. U03")
    parser.add_argument("--top", type=int, default=5, help="how many recommendations (default 5)")
    parser.add_argument("--demo", action="store_true", help="run both methods and the hit-rate check")
    args = parser.parse_args()

    movies = load_movies()
    ratings = build_ratings(movies)
    cb = ContentBased(movies)
    cf = CollaborativeFiltering(movies, ratings)

    if args.movie:
        print_list(f"Because you watched '{args.movie}':", cb.similar_to(args.movie, args.top), "similarity")
        return 0
    if args.user:
        if args.user not in ratings:
            raise SystemExit(f"Unknown user '{args.user}'. Known users: {', '.join(ratings)}")
        print(f"User {args.user} likes: {', '.join(USER_PREFERENCES[args.user])}\n")
        print_list(f"Collaborative filtering for {args.user}:", cf.recommend(args.user, args.top), "predicted")
        return 0

    if not args.demo:
        parser.print_help()
        print("\nTip: start with --demo")
        return 0

    print_list("Content-based: movies similar to 'Inception'", cb.similar_to("Inception", args.top), "similarity")
    print_list("Collaborative filtering for user U03", cf.recommend("U03", args.top), "predicted")

    report = hit_rate_at_k(cf, cb, k=args.top)
    print("Leave-one-out check")
    print(f"  Users tested:        {report['users']}")
    print(f"  Content-based hit@{report['k']}: {report['content']:.0%}")
    print(f"  Collaborative hit@{report['k']}: {report['collaborative']:.0%}")
    print("  (A hit means the hidden well-liked movie came back in the top list.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

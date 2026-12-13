"""Loading, cleaning and leakage-safe temporal splitting of MovieLens data."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import DATA_RAW, RELEVANT_RATING, TEST_FRACTION

_YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def parse_year(title: str) -> float:
    match = _YEAR_RE.search(title)
    return float(match.group(1)) if match else np.nan


def split_genres(raw: str) -> list[str]:
    if not isinstance(raw, str) or raw.strip() in ("", "(no genres listed)"):
        return []
    return [g.strip() for g in raw.split("|") if g.strip()]


def load_raw(raw_dir=DATA_RAW):
    ratings = pd.read_csv(raw_dir / "ratings.csv")
    movies = pd.read_csv(raw_dir / "movies.csv")
    return ratings, movies


def clean(ratings: pd.DataFrame, movies: pd.DataFrame):
    ratings = ratings.drop_duplicates(subset=["userId", "movieId", "timestamp"]).copy()
    ratings = ratings[ratings["rating"].between(0.5, 5.0)]
    ratings = ratings.dropna(subset=["userId", "movieId"]).astype({"userId": int, "movieId": int})

    movies = movies.drop_duplicates(subset=["movieId"]).copy()
    movies["genres_list"] = movies["genres"].map(split_genres)
    movies["year"] = movies["title"].map(parse_year)

    known = set(movies["movieId"])
    ratings = ratings[ratings["movieId"].isin(known)].copy()
    ratings["date"] = pd.to_datetime(ratings["timestamp"], unit="s")
    return ratings, movies


def temporal_split(ratings: pd.DataFrame, test_fraction: float = TEST_FRACTION):
    """Per-user holdout of the most recent interactions (no future leakage)."""
    ratings = ratings.sort_values(["userId", "timestamp"], kind="mergesort")
    sizes = ratings.groupby("userId")["movieId"].transform("size")
    rank_from_end = ratings.groupby("userId").cumcount(ascending=False)
    n_test = (sizes * test_fraction).round().clip(lower=1)
    is_test = rank_from_end < n_test
    train = ratings[~is_test].copy()
    test = ratings[is_test].copy()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def filter_evaluable(test: pd.DataFrame, train: pd.DataFrame, min_train: int = 5):
    counts = train.groupby("userId").size()
    keep = counts[counts >= min_train].index
    return test[test["userId"].isin(keep)].copy()


def relevance(test: pd.DataFrame, threshold: float = RELEVANT_RATING) -> pd.DataFrame:
    rel = test[test["rating"] >= threshold]
    return rel.groupby("userId")["movieId"].apply(list).to_dict()


def catalog(ratings: pd.DataFrame) -> tuple[list[int], list[int]]:
    users = sorted(ratings["userId"].unique().tolist())
    movies = sorted(ratings["movieId"].unique().tolist())
    return users, movies

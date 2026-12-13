"""Feature engineering: genre matrices, movie popularity table, user profiles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import MultiLabelBinarizer

from .data import split_genres


def genre_names(movies: pd.DataFrame) -> list[str]:
    names = set()
    for genres in movies["genres_list"]:
        names.update(genres)
    return sorted(names)


def build_genre_matrix(item_ids, movies: pd.DataFrame):
    """Binary (items x genres) matrix aligned to the catalogue order."""
    movies = movies.set_index("movieId")
    genre_lists = [split_genres(movies.loc[int(m), "genres"]) if int(m) in movies.index else []
                   for m in item_ids]
    mlb = MultiLabelBinarizer()
    matrix = mlb.fit_transform(genre_lists).astype(np.float32)
    return sparse.csr_matrix(matrix), list(mlb.classes_)


def movie_table(train: pd.DataFrame, movies: pd.DataFrame, bayes_prior: float = 25.0) -> pd.DataFrame:
    stats = train.groupby("movieId")["rating"].agg(["count", "mean"]).rename(
        columns={"count": "n_ratings", "mean": "mean_rating"})
    table = movies[["movieId", "title", "year", "genres_list"]].merge(
        stats, left_on="movieId", right_index=True, how="left")
    table["n_ratings"] = table["n_ratings"].fillna(0).astype(int)
    global_mean = train["rating"].mean()
    table["bayes_rating"] = (
        table["n_ratings"] * table["mean_rating"].fillna(0) + bayes_prior * global_mean
    ) / (table["n_ratings"] + bayes_prior)
    return table.sort_values("n_ratings", ascending=False).reset_index(drop=True)


def user_features(train: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    """User-level behaviour and taste features used for segmentation."""
    movie_meta = movies.set_index("movieId")
    train = train.copy()
    train["year"] = train["movieId"].map(movie_meta["year"])
    max_ts = train["timestamp"].max()

    agg = train.groupby("userId").agg(
        n_ratings=("rating", "size"),
        mean_rating=("rating", "mean"),
        std_rating=("rating", "std"),
        pos_ratio=("rating", lambda s: (s >= 4.0).mean()),
        neg_ratio=("rating", lambda s: (s <= 2.0).mean()),
        mean_year=("year", "mean"),
        first_ts=("timestamp", "min"),
        last_ts=("timestamp", "max"),
    )
    agg["std_rating"] = agg["std_rating"].fillna(0.0)
    agg["mean_year"] = agg["mean_year"].fillna(movie_meta["year"].median())
    agg["recency_days"] = (max_ts - agg["last_ts"]) / 86400.0
    agg["tenure_days"] = (agg["last_ts"] - agg["first_ts"]) / 86400.0
    agg = agg.drop(columns=["first_ts", "last_ts"])

    item_ids = sorted(train["movieId"].unique())
    genre_matrix, names = build_genre_matrix(item_ids, movies)
    item_pos = {m: i for i, m in enumerate(item_ids)}
    rows = train["userId"].map({u: i for i, u in enumerate(sorted(train["userId"].unique()))}).to_numpy()
    cols = train["movieId"].map(item_pos).to_numpy()
    user_genres = sparse.csr_matrix((np.ones(len(train)), (rows, cols)),
                                    shape=(train["userId"].nunique(), len(item_ids))) @ genre_matrix
    totals = np.asarray(user_genres.sum(axis=1)).ravel()
    totals[totals == 0] = 1.0
    shares = user_genres.multiply(1.0 / totals[:, None]).toarray()
    genre_df = pd.DataFrame(shares, columns=[f"g_{g}" for g in names],
                            index=sorted(train["userId"].unique()))
    genre_df.index.name = "userId"
    result = agg.join(genre_df, how="left").fillna(0.0)
    result["log_n_ratings"] = np.log1p(result["n_ratings"])
    return result


def user_genre_shares(features: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in features.columns if c.startswith("g_")]
    return features[cols].rename(columns=lambda c: c[2:])

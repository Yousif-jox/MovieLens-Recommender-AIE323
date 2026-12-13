"""Audience segmentation on genre preference profiles (cosine space).

Users are described by the share of their ratings that fall in each genre
(multi-label, so shares sum to one). Clustering in this L2-normalised space
captures taste similarity while ignoring how many ratings a user produced;
activity and rating behaviour are then used to *describe* the segments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from .config import RANDOM_STATE

PROFILE_FEATURES = [
    "n_ratings", "mean_rating", "std_rating", "pos_ratio", "neg_ratio",
    "mean_year", "recency_days", "tenure_days",
]


def feature_matrix(features: pd.DataFrame):
    genre_cols = [c for c in features.columns if c.startswith("g_")]
    X = normalize(features[genre_cols].to_numpy(), norm="l2")
    return X, genre_cols


def choose_k(X: np.ndarray, ks=range(2, 11), tolerance: float = 0.01):
    """Pick the largest k whose silhouette is within `tolerance` of the best.

    Near-tied solutions are broken towards more actionable granularity.
    """
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        score = silhouette_score(X, km.labels_, metric="cosine")
        sizes = np.bincount(km.labels_)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": score,
                     "min_cluster_share": sizes.min() / len(X)})
    table = pd.DataFrame(rows)
    best = table["silhouette"].max()
    eligible = table[(table["silhouette"] >= best - tolerance) &
                     (table["min_cluster_share"] >= 0.05)]
    best_k = int(eligible["k"].max())
    return table, best_k


def fit_kmeans(X: np.ndarray, k: int):
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(X)


def compare_hierarchical(X: np.ndarray, labels: np.ndarray, k: int):
    hc = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    return {
        "kmeans_silhouette": float(silhouette_score(X, labels, metric="cosine")),
        "hierarchical_silhouette": float(silhouette_score(X, hc.labels_, metric="cosine")),
        "hierarchical_labels": hc.labels_,
    }


def pca_projection(X: np.ndarray, labels: np.ndarray):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X)
    return coords, pca.explained_variance_ratio_


def name_clusters(features: pd.DataFrame, labels: np.ndarray, genre_shares: pd.DataFrame):
    df = features.copy()
    df["cluster"] = labels
    overall = df[PROFILE_FEATURES].mean()
    genre_mean = genre_shares.mean()
    names, profiles = {}, []
    for c, group in df.groupby("cluster"):
        idx = group.index
        mean = group[PROFILE_FEATURES].mean()
        deviation = (genre_shares.loc[idx].mean() - genre_mean).sort_values(ascending=False)
        top_genres = deviation.head(3).index.tolist()
        active = mean["n_ratings"] > overall["n_ratings"] * 1.25
        casual = mean["n_ratings"] < overall["n_ratings"] * 0.7
        generous = mean["mean_rating"] > overall["mean_rating"] + 0.08
        critical = mean["mean_rating"] < overall["mean_rating"] - 0.08
        modifier = ("Active " if active else "Casual " if casual else "")
        mood = "Generous " if generous else "Critical " if critical else ""
        label = " & ".join(g.capitalize() for g in top_genres[:2])
        names[int(c)] = f"{modifier}{mood}{label} Fans".replace("  ", " ")
        profiles.append({
            "cluster": int(c), "size": int(len(group)),
            "share": round(len(group) / len(df), 3),
            "avg_ratings": round(float(mean["n_ratings"]), 1),
            "avg_rating": round(float(mean["mean_rating"]), 2),
            "pos_ratio": round(float(mean["pos_ratio"]), 2),
            "neg_ratio": round(float(mean["neg_ratio"]), 2),
            "top_genres": ", ".join(top_genres),
            "name": names[int(c)],
        })
    profile_df = pd.DataFrame(profiles).sort_values("size", ascending=False).reset_index(drop=True)
    return names, profile_df

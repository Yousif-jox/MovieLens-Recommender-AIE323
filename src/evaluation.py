"""Rating and ranking evaluation with leakage-safe held-out interactions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RELEVANT_RATING


def rating_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_true - y_pred
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "n": int(len(y_true)),
    }


def evaluate_rating(model, test: pd.DataFrame) -> dict:
    preds = model.predict(test["userId"].to_numpy(), test["movieId"].to_numpy())
    return rating_metrics(test["rating"].to_numpy(), preds)


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    order = np.argpartition(-scores, k - 1)[:k]
    return order[np.argsort(-scores[order])]


def _ndcg(hit_mask: np.ndarray, k: int) -> float:
    gains = hit_mask[:k].astype(float)
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    dcg = float((gains * discounts).sum())
    ideal = np.ones(min(len(hit_mask), k))
    idcg = float((ideal * discounts[: len(ideal)]).sum())
    return dcg / idcg if idcg > 0 else 0.0


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def evaluate_ranking(model, relevance: dict[int, list[int]], genre_binary: np.ndarray,
                     popularity: np.ndarray, k: int = 10, min_relevant: int = 1) -> tuple[pd.DataFrame, dict]:
    """Full-catalogue ranking evaluation per user with hit, NDCG, coverage, diversity."""
    n_items = len(model.catalog.item_ids)
    pop_total = popularity.sum() + n_items
    genre_sets = [set(np.flatnonzero(genre_binary[i]).tolist()) for i in range(n_items)]
    rows = []
    covered: set[int] = set()
    for user_id, rel_movies in relevance.items():
        if user_id not in model.u_idx:
            continue
        rel_pos = {model.i_idx[m] for m in rel_movies if m in model.i_idx}
        if len(rel_pos) < min_relevant:
            continue
        scores = model.score_user(int(user_id)).astype(np.float64).copy()
        scores[model.rated_items(int(user_id))] = -np.inf
        top = _top_k(scores, k)
        hits = np.array([1 if i in rel_pos else 0 for i in top])
        genre_div = np.mean([1 - _jaccard(genre_sets[a], genre_sets[b])
                             for x, a in enumerate(top) for b in top[x + 1:]]) if k > 1 else 0.0
        novelty = float(np.mean([-np.log2((popularity[i] + 1) / pop_total) for i in top]))
        covered.update(int(i) for i in top)
        rows.append({
            "userId": int(user_id),
            "precision": hits.mean(),
            "recall": hits.sum() / len(rel_pos),
            "ndcg": _ndcg(hits, k),
            "hit": float(hits.any()),
            "novelty": novelty,
            "ild": float(genre_div),
            "n_relevant": len(rel_pos),
        })
    per_user = pd.DataFrame(rows)
    aggregate = {
        "users": int(len(per_user)),
        "precision@10": float(per_user["precision"].mean()),
        "recall@10": float(per_user["recall"].mean()),
        "ndcg@10": float(per_user["ndcg"].mean()),
        "hit@10": float(per_user["hit"].mean()),
        "novelty": float(per_user["novelty"].mean()),
        "ild": float(per_user["ild"].mean()),
        "coverage": float(len(covered) / n_items),
    }
    return per_user, aggregate


def cold_start_analysis(per_user: pd.DataFrame, train_counts: pd.Series, k: int = 10) -> pd.DataFrame:
    df = per_user.copy()
    df["train_ratings"] = df["userId"].map(train_counts)
    bins = pd.cut(df["train_ratings"], [0, 20, 50, 100, np.inf],
                  labels=["<20", "20-50", "50-100", "100+"])
    return (
        df.groupby(bins, observed=True)
        .agg(users=("userId", "size"), ndcg=("ndcg", "mean"),
             precision=("precision", "mean"), recall=("recall", "mean"))
        .round(4)
        .reset_index(names="ratings_bin")
    )

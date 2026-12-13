"""Recommender models used by both the experiments and the deployed app.

All models work on a fixed (user x item) catalogue grid built from the training
matrix, so train-time and inference-time preprocessing are identical.
"""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize

from .config import CANDIDATE_K, RANDOM_STATE

RATING_MIN, RATING_MAX = 0.5, 5.0
UNSEEN_SCORE = -1e9


def _iterative_biases(X: sparse.csr_matrix, lam_u: float = 5.0, lam_i: float = 5.0, iters: int = 10):
    n_users, n_items = X.shape
    counts_u = np.asarray((X > 0).sum(axis=1)).ravel()
    counts_i = np.asarray((X > 0).sum(axis=0)).ravel()
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    mu = X.data.mean()
    for _ in range(iters):
        resid = X.copy()
        resid.data = X.data - mu - bi[X.indices]
        bu = np.asarray(resid.sum(axis=1)).ravel() / (lam_u + counts_u)
        resid = X.copy()
        resid.data = X.data - mu - bu[X.nonzero()[0]]
        bi = np.asarray(resid.sum(axis=0)).ravel() / (lam_i + counts_i)
    return float(mu), bu, bi


@dataclass
class Catalog:
    user_ids: np.ndarray
    item_ids: np.ndarray

    @property
    def users(self) -> dict[int, int]:
        return {int(u): i for i, u in enumerate(self.user_ids)}

    @property
    def items(self) -> dict[int, int]:
        return {int(m): i for i, m in enumerate(self.item_ids)}


class _Base:
    name = "base"

    def __init__(self, user_ids, item_ids, train: pd.DataFrame):
        self.catalog = Catalog(np.asarray(sorted(user_ids)), np.asarray(sorted(item_ids)))
        self.u_idx = self.catalog.users
        self.i_idx = self.catalog.items
        rows = train["userId"].map(self.u_idx).to_numpy()
        cols = train["movieId"].map(self.i_idx).to_numpy()
        ok = ~(pd.isna(rows) | pd.isna(cols))
        self.X = sparse.csr_matrix(
            (train["rating"].to_numpy(dtype=np.float32)[ok],
             (rows[ok].astype(int), cols[ok].astype(int))),
            shape=(len(self.catalog.user_ids), len(self.catalog.item_ids)),
        )
        self.R = (self.X > 0).astype(np.float32)
        self.counts_u = np.asarray(self.R.sum(axis=1)).ravel()
        self.counts_i = np.asarray(self.R.sum(axis=0)).ravel()
        self.user_mean = np.divide(
            np.asarray(self.X.sum(axis=1)).ravel(),
            self.counts_u,
            out=np.full(self.X.shape[0], self.X.data.mean()),
            where=self.counts_u > 0,
        ).astype(np.float32)

    def rated_items(self, u: int) -> np.ndarray:
        row = self.X.getrow(self.u_idx[int(u)])
        return row.indices

    def _exclude(self, scores: np.ndarray, u: int) -> np.ndarray:
        scores[self.rated_items(u)] = UNSEEN_SCORE
        return scores

    def recommend(self, user_id: int, n: int = 10) -> pd.DataFrame:
        scores = self._exclude(self.score_user(int(user_id)), int(user_id))
        order = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        order = order[np.argsort(-scores[order])]
        return pd.DataFrame({
            "movieId": self.catalog.item_ids[order].astype(int),
            "score": scores[order].round(4),
        })

    def score_user(self, user_id: int) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class PopularityRecommender(_Base):
    name = "Popularity baseline"

    def fit(self):
        self.scores = np.log1p(self.counts_i).astype(np.float32)
        return self

    def score_user(self, user_id: int) -> np.ndarray:
        return self.scores.copy()


class BiasBaseline(_Base):
    name = "Bias baseline"

    def fit(self):
        self.mu, self.bu, self.bi = _iterative_biases(self.X)
        return self

    def _pred(self, u_pos, i_pos):
        return np.clip(self.mu + self.bu[u_pos] + self.bi[i_pos], RATING_MIN, RATING_MAX)

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        u_pos = np.array([self.u_idx.get(int(u), -1) for u in user_ids])
        i_pos = np.array([self.i_idx.get(int(m), -1) for m in movie_ids])
        out = np.full(len(u_pos), self.mu, dtype=np.float32)
        ok = (u_pos >= 0) & (i_pos >= 0)
        out[ok] = self._pred(u_pos[ok], i_pos[ok])
        return out

    def score_user(self, user_id: int) -> np.ndarray:
        return self._pred(np.full(len(self.catalog.item_ids), self.u_idx[int(user_id)]),
                          np.arange(len(self.catalog.item_ids)))


class UserKNN(_Base):
    name = "User-based CF"

    def fit(self, k: int = 30):
        self.k = k
        centered = self.X.copy()
        centered.data = self.X.data - self.user_mean[self.X.nonzero()[0]]
        norms = np.sqrt(np.asarray(centered.multiply(centered).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        normed = sparse.diags(1.0 / norms) @ centered
        sims = (normed @ normed.T).toarray().astype(np.float32)
        np.fill_diagonal(sims, 0.0)
        kk = min(k, sims.shape[1] - 1)
        order = np.argsort(-sims, axis=1)[:, :kk]
        self.neighbors = order
        self.neighbor_sims = np.take_along_axis(sims, order, axis=1)
        self.centered = centered.tocsr()
        return self

    def _scores(self, u_pos: int) -> np.ndarray:
        sims = np.zeros(len(self.catalog.user_ids), dtype=np.float32)
        sims[self.neighbors[u_pos]] = self.neighbor_sims[u_pos]
        num = sims @ self.centered
        den = np.abs(sims) @ self.R
        scores = self.user_mean[u_pos] + np.divide(
            num, den, out=np.zeros_like(num), where=den > 0)
        fallback = self._base_pred(u_pos)
        scores[den == 0] = fallback[den == 0]
        return np.clip(scores, RATING_MIN, RATING_MAX).astype(np.float32)

    def _base_pred(self, u_pos: int) -> np.ndarray:
        return np.full(len(self.catalog.item_ids), self.user_mean[u_pos], dtype=np.float32)

    def score_user(self, user_id: int) -> np.ndarray:
        return self._scores(self.u_idx[int(user_id)])

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        out = np.empty(len(user_ids), dtype=np.float32)
        cache: dict[int, np.ndarray] = {}
        for n, (u, m) in enumerate(zip(user_ids, movie_ids)):
            u_pos = self.u_idx[int(u)]
            if u_pos not in cache:
                cache[u_pos] = self._scores(u_pos)
            out[n] = cache[u_pos][self.i_idx[int(m)]] if int(m) in self.i_idx else self.user_mean[u_pos]
        return out


class ItemKNN(_Base):
    name = "Item-based CF"

    def fit(self, k: int = 50):
        self.k = k
        centered = self.X.copy()
        centered.data = self.X.data - self.user_mean[self.X.nonzero()[0]]
        normed = normalize(centered, norm="l2", axis=0)
        sims = (normed.T @ normed).tocsc().astype(np.float32)
        sims.setdiag(0.0)
        sims.eliminate_zeros()
        kk = min(k, sims.shape[0] - 1)
        rows, cols, vals = [], [], []
        for j in range(sims.shape[1]):
            start, end = sims.indptr[j], sims.indptr[j + 1]
            if start == end:
                continue
            idx = sims.indices[start:end]
            val = sims.data[start:end]
            if len(val) > kk:
                top = np.argpartition(-val, kk - 1)[:kk]
                idx, val = idx[top], val[top]
            rows.append(np.full(len(idx), j))
            cols.append(idx)
            vals.append(val)
        self.S = sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=sims.shape,
        )
        self.absS = abs(self.S)
        self.mu, self.bu, self.bi = _iterative_biases(self.X)
        return self

    def _scores(self, u_pos: int) -> np.ndarray:
        row = self.X.getrow(u_pos)
        w = np.zeros(len(self.catalog.item_ids), dtype=np.float32)
        w[row.indices] = row.data
        num = self.S @ w
        den = self.absS @ (row.toarray().ravel() > 0).astype(np.float32)
        baseline = self.mu + self.bu[u_pos] + self.bi
        scores = np.divide(num, den, out=baseline.astype(np.float32), where=den > 0)
        return np.clip(scores, RATING_MIN, RATING_MAX).astype(np.float32)

    def score_user(self, user_id: int) -> np.ndarray:
        return self._scores(self.u_idx[int(user_id)])

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        out = np.empty(len(user_ids), dtype=np.float32)
        cache: dict[int, np.ndarray] = {}
        for n, (u, m) in enumerate(zip(user_ids, movie_ids)):
            u_pos = self.u_idx[int(u)]
            if u_pos not in cache:
                cache[u_pos] = self._scores(u_pos)
            out[n] = cache[u_pos][self.i_idx[int(m)]] if int(m) in self.i_idx else self.mu
        return out

    def explain(self, user_id: int, movie_id: int, top: int = 3) -> list[tuple[int, float]]:
        if int(movie_id) not in self.i_idx:
            return []
        j = self.i_idx[int(movie_id)]
        rated = self.rated_items(user_id)
        start, end = self.S.indptr[j], self.S.indptr[j + 1]
        neighbors = dict(zip(self.S.indices[start:end], self.S.data[start:end]))
        shared = [(int(self.catalog.item_ids[r]), float(neighbors[r])) for r in rated if r in neighbors]
        shared.sort(key=lambda x: -x[1])
        return shared[:top]


class SVDRecommender(_Base):
    name = "SVD matrix factorization"

    def fit(self, n_factors: int = 50):
        self.n_factors = n_factors
        self.mu, self.bu, self.bi = _iterative_biases(self.X)
        resid = self.X.copy()
        resid.data = self.X.data - self.mu - self.bu[self.X.nonzero()[0]] - self.bi[self.X.indices]
        k = min(n_factors, min(resid.shape) - 1)
        U, s, Vt = svds(resid.astype(np.float64), k=k, random_state=RANDOM_STATE)
        order = np.argsort(-s)
        self.user_f = (U[:, order] * s[order]).astype(np.float32)
        self.item_f = Vt[order].T.astype(np.float32)
        return self

    def _scores(self, u_pos: int) -> np.ndarray:
        scores = self.mu + self.bu[u_pos] + self.bi + self.user_f[u_pos] @ self.item_f.T
        return np.clip(scores, RATING_MIN, RATING_MAX).astype(np.float32)

    def score_user(self, user_id: int) -> np.ndarray:
        return self._scores(self.u_idx[int(user_id)])

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        out = np.empty(len(user_ids), dtype=np.float32)
        for n, (u, m) in enumerate(zip(user_ids, movie_ids)):
            u_pos = self.u_idx.get(int(u))
            i_pos = self.i_idx.get(int(m))
            if u_pos is None:
                out[n] = self.mu
            elif i_pos is None:
                out[n] = self.mu + self.bu[u_pos]
            else:
                out[n] = np.clip(
                    self.mu + self.bu[u_pos] + self.bi[i_pos]
                    + float(self.user_f[u_pos] @ self.item_f[i_pos]),
                    RATING_MIN, RATING_MAX)
        return out


class ContentGenreRecommender(_Base):
    name = "Genre content baseline"

    def __init__(self, user_ids, item_ids, train, genre_matrix: sparse.csr_matrix,
                 idf: np.ndarray | None = None):
        super().__init__(user_ids, item_ids, train)
        self.M = normalize(genre_matrix, norm="l2", axis=1)
        self.idf = idf

    def fit(self):
        weights = self.X.copy()
        weights.data = weights.data - 3.0
        self.profiles = (weights @ self.M).astype(np.float32)
        return self

    def _profile(self, u_pos: int):
        return self.profiles.getrow(u_pos).toarray().ravel()

    def _cosine(self, profile: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(profile)
        if norm == 0:
            return np.zeros(len(self.catalog.item_ids), dtype=np.float32)
        return (self.M @ (profile / norm)).astype(np.float32)

    def score_user(self, user_id: int) -> np.ndarray:
        return self._cosine(self._profile(self.u_idx[int(user_id)]))


class ColdStartRecommender:
    """Blends content similarity with popularity for users without history."""

    def __init__(self, content: ContentGenreRecommender, popularity: PopularityRecommender):
        self.content = content
        self.popularity = popularity

    def recommend(self, ratings: dict[int, float], n: int = 10) -> pd.DataFrame:
        profile = np.zeros(self.content.M.shape[1], dtype=np.float32)
        valid = 0
        for movie_id, rating in ratings.items():
            j = self.content.i_idx.get(int(movie_id))
            if j is None:
                continue
            w = float(rating) - 3.0
            profile += w * self.content.M.getrow(j).toarray().ravel()
            valid += 1
        if valid == 0:
            scores = self.popularity.score_user(-1)
        else:
            cos = self.content._cosine(profile)
            scores = cos + 0.01 * self.popularity.scores
        for movie_id in ratings:
            j = self.content.i_idx.get(int(movie_id))
            if j is not None:
                scores[j] = UNSEEN_SCORE
        order = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        order = order[np.argsort(-scores[order])]
        return pd.DataFrame({
            "movieId": self.content.catalog.item_ids[order].astype(int),
            "score": scores[order].round(4),
        })


class HybridRecommender(_Base):
    """Personalised SVD scores calibrated with a popularity prior.

    Both score vectors are standardised per user before blending; the blend
    weight is tuned on a temporal validation split, never on the test set.
    """

    name = "Hybrid SVD + Popularity"

    def __init__(self, user_ids, item_ids, train, svd: SVDRecommender,
                 popularity: PopularityRecommender, lam: float = 0.8):
        super().__init__(user_ids, item_ids, train)
        self.svd = svd
        self.popularity = popularity
        self.lam = lam

    def _blend(self, u_pos: int) -> np.ndarray:
        a = self.svd._scores(u_pos)
        p = self.popularity.scores
        az = (a - a.mean()) / (a.std() + 1e-9)
        pz = (p - p.mean()) / (p.std() + 1e-9)
        return (az + self.lam * pz).astype(np.float32)

    def score_user(self, user_id: int) -> np.ndarray:
        return self._blend(self.u_idx[int(user_id)])

    def predict(self, user_ids, movie_ids) -> np.ndarray:
        return self.svd.predict(user_ids, movie_ids)


def save_bundle(path, **objects):
    joblib.dump(objects, path, compress=3)


def load_bundle(path):
    return joblib.load(path)

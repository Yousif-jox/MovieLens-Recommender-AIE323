"""Interactive what-if simulator over the fused hybrid scorer.

The baseline ranking is exactly the hybrid model used by the app:
    z(svd) + lambda * z(popularity).
The simulator lets a user change lambda, add a genre preference profile, and
re-blend a content score computed by the trained genre model:
    z(svd) + lambda * z(popularity) + strength * z(M @ e)
where e is the L2-normalised genre emphasis vector. With the default lambda and
no emphasis the two rankings are identical, which is the sanity check used in
scripts/verify_bonus.py. Everything shown comes from the trained bundle and the
held-out test split; the simulator predicts, it does not establish causation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RELEVANT_RATING
from .evaluation import _ndcg
from .recommenders import UNSEEN_SCORE

FOCUS_GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Horror"]

PRESETS: dict[str, dict] = {
    "Action over romance": {
        "lam": 3.0, "strength": 1.5, "genres": {"Action": 1.0, "Romance": -1.0}},
    "Ignore popularity": {"lam": 0.0, "strength": 1.0, "genres": {}},
    "Sci-Fi night": {
        "lam": 3.0, "strength": 2.5, "genres": {"Sci-Fi": 1.0, "Horror": -1.0}},
}

DISCLAIMER = ("Model predictions do not establish causation: this simulator shows how the "
              "trained scoring function re-ranks the catalogue under changed inputs, not what "
              "would happen to a real user in the world.")


def _z(values: np.ndarray) -> np.ndarray:
    return (values - values.mean()) / (values.std() + 1e-9)


@dataclass
class WhatIfResult:
    user_id: int
    lam: float
    strength: float
    genre_weights: dict
    base: pd.DataFrame
    modified: pd.DataFrame
    summary: dict
    genre_share: pd.DataFrame
    interpretation: str


class WhatIfSimulator:
    def __init__(self, bundle: dict, history: pd.DataFrame, test: pd.DataFrame | None = None):
        self.b = bundle
        self.hybrid = bundle["hybrid"]
        self.svd = bundle["svd"]
        self.content = bundle["content"]
        self.popularity = bundle["popularity"]
        self.genres = list(bundle["genres"])
        self.genre_index = {g: i for i, g in enumerate(self.genres)}

        movies = bundle["movie_table"].copy()
        movies["genres_list"] = movies["genres_list"].apply(
            lambda g: g if isinstance(g, list) else [])
        self.movies = movies.set_index("movieId")
        self.item_ids = np.asarray(self.hybrid.catalog.item_ids, dtype=int)
        self.counts = self.movies.loc[self.item_ids, "n_ratings"].to_numpy(dtype=float)

        self.relevant: dict[int, np.ndarray] = {}
        if test is not None and len(test):
            hits = test[test["rating"] >= RELEVANT_RATING]
            for user_id, group in hits.groupby("userId"):
                mask = np.zeros(len(self.item_ids), dtype=bool)
                positions = [self.hybrid.i_idx[int(m)] for m in group["movieId"]
                             if int(m) in self.hybrid.i_idx]
                mask[positions] = True
                self.relevant[int(user_id)] = mask

    # ------------------------------------------------------------------ scoring
    def _scores(self, user_id: int, lam: float, genre_weights: dict, strength: float):
        u_pos = self.hybrid.u_idx[int(user_id)]
        az = _z(self.svd._scores(u_pos))
        pz = _z(self.popularity.scores)
        base = az + self.hybrid.lam * pz

        emphasis = np.zeros(len(self.genres), dtype=float)
        for genre, weight in genre_weights.items():
            if genre in self.genre_index:
                emphasis[self.genre_index[genre]] = float(weight)
        norm = np.linalg.norm(emphasis)
        if norm > 0 and strength > 0:
            unit = emphasis / norm
            content_scores = np.asarray(self.content.M @ unit).ravel()
            content_z = _z(content_scores)
        else:
            content_z = np.zeros_like(az)
        modified = az + float(lam) * pz + float(strength) * content_z

        rated = self.hybrid.rated_items(int(user_id))
        base = base.copy()
        modified = modified.copy()
        base[rated] = UNSEEN_SCORE
        modified[rated] = UNSEEN_SCORE
        return base, modified

    def _list_frame(self, user_id: int, order: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
        ids = self.item_ids[order]
        preds = self.svd.predict(np.full(len(ids), int(user_id)), ids)
        frame = pd.DataFrame({
            "movieId": ids,
            "Title": self.movies.loc[ids, "title"].to_numpy(),
            "Year": self.movies.loc[ids, "year"].to_numpy(),
            "Genres": [" • ".join(self.movies.loc[m, "genres_list"]) for m in ids],
            "Predicted rating": np.round(preds, 2),
            "Score": np.round(scores[order], 2),
        })
        return frame

    def _genre_share(self, base_ids, modified_ids) -> pd.DataFrame:
        def share(ids):
            total = len(ids)
            counts = {g: 0 for g in self.genres}
            for movie_id in ids:
                for genre in self.movies.loc[movie_id, "genres_list"]:
                    counts[genre] = counts.get(genre, 0) + 1
            return {g: counts[g] / total for g in self.genres}

        base = share(base_ids)
        mod = share(modified_ids)
        rows = [{"Genre": g, "Baseline share": base[g], "What-if share": mod[g]}
                for g in self.genres if base[g] or mod[g]]
        return pd.DataFrame(rows).sort_values(
            "What-if share", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------ public API
    def simulate(self, user_id: int, lam: float | None = None,
                 genre_weights: dict | None = None,
                 strength: float = 1.0, n: int = 10) -> WhatIfResult:
        user_id = int(user_id)
        if user_id not in self.hybrid.u_idx:
            raise KeyError(f"user {user_id} is not in the modelled catalogue")
        lam = self.hybrid.lam if lam is None else float(lam)
        genre_weights = dict(genre_weights or {})

        base_scores, mod_scores = self._scores(user_id, lam, genre_weights, strength)
        base_order = np.argsort(-base_scores)[:n]
        mod_order = np.argsort(-mod_scores)[:n]
        base_ids = self.item_ids[base_order].tolist()
        mod_ids = self.item_ids[mod_order].tolist()

        base_frame = self._list_frame(user_id, base_order, base_scores)
        mod_frame = self._list_frame(user_id, mod_order, mod_scores)

        overlap = len(set(base_ids) & set(mod_ids))
        mask = self.relevant.get(user_id)
        base_ndcg = mod_ndcg = None
        if mask is not None:
            base_ndcg = _ndcg(mask[base_order], n)
            mod_ndcg = _ndcg(mask[mod_order], n)

        summary = {
            "overlap": overlap,
            "changed": n - overlap,
            "new_titles": [self.movies.loc[m, "title"] for m in mod_ids if m not in base_ids],
            "mean_pop_base": float(self.counts[base_order].mean()),
            "mean_pop_mod": float(self.counts[mod_order].mean()),
            "mean_pred_base": float(base_frame["Predicted rating"].mean()),
            "mean_pred_mod": float(mod_frame["Predicted rating"].mean()),
            "ndcg_base": base_ndcg,
            "ndcg_mod": mod_ndcg,
            "n_relevant": 0 if mask is None else int(mask.sum()),
        }
        genre_share = self._genre_share(base_ids, mod_ids)
        interpretation = self._interpret(summary, genre_share, lam, strength, genre_weights)
        return WhatIfResult(user_id=user_id, lam=lam, strength=float(strength),
                            genre_weights=genre_weights, base=base_frame,
                            modified=mod_frame, summary=summary,
                            genre_share=genre_share, interpretation=interpretation)

    def _interpret(self, summary: dict, genre_share: pd.DataFrame, lam: float,
                   strength: float, weights: dict) -> str:
        parts = [f"{summary['overlap']} of the top 10 stay in place; "
                 f"{summary['changed']} picks change."]
        pop_base, pop_mod = summary["mean_pop_base"], summary["mean_pop_mod"]
        if abs(pop_mod - pop_base) < 0.5:
            parts.append(f"Mean popularity of the picks stays at {pop_base:.0f} training ratings.")
        else:
            direction = "falls" if pop_mod < pop_base else "rises"
            parts.append(f"Mean popularity of the picks {direction} from {pop_base:.0f} to "
                         f"{pop_mod:.0f} training ratings.")
        if summary["ndcg_base"] is not None and summary["n_relevant"]:
            delta = summary["ndcg_mod"] - summary["ndcg_base"]
            parts.append(f"Held-out NDCG@10 goes from {summary['ndcg_base']:.3f} to "
                         f"{summary['ndcg_mod']:.3f} ({delta:+.3f}) against "
                         f"{summary['n_relevant']} relevant test movies.")
        if summary["new_titles"]:
            shown = ", ".join(summary["new_titles"][:2])
            parts.append(f"New entrants include {shown}.")
        if len(genre_share):
            shares = genre_share.copy()
            shares["delta"] = shares["What-if share"] - shares["Baseline share"]
            top = shares.reindex(shares["delta"].abs().sort_values(ascending=False).index)
            movers = [f"{row['Genre']} {row['delta']:+.0%}"
                      for _, row in top.head(2).iterrows() if abs(row["delta"]) >= 0.05]
            if movers:
                parts.append("Genre mix of the top 10 shifts: " + ", ".join(movers) + ".")
        emphasis = [f"{g} {w:+.1f}" for g, w in weights.items() if abs(w) > 0]
        setting = f"lambda {lam:.1f}"
        if emphasis and strength > 0:
            setting += f", content strength {strength:.1f}, emphasis " + ", ".join(emphasis)
        parts.append(f"Settings: {setting}.")
        parts.append(DISCLAIMER)
        return " ".join(parts)


# ---------------------------------------------------------------------- figure
def _short(title: str, limit: int = 24) -> str:
    return title if len(title) <= limit else title[: limit - 1] + "…"


def make_figure(result: WhatIfResult, simulator: WhatIfSimulator, n: int = 10):
    """Two panels: rank movement of the union of picks and the genre mix."""
    import matplotlib.pyplot as plt

    base_scores, mod_scores = simulator._scores(
        result.user_id, result.lam, result.genre_weights, result.strength)
    base_rank = pd.Series(np.argsort(np.argsort(-base_scores)) + 1,
                          index=simulator.item_ids)
    mod_rank = pd.Series(np.argsort(np.argsort(-mod_scores)) + 1,
                         index=simulator.item_ids)
    union = list(dict.fromkeys(result.base["movieId"].tolist() +
                               result.modified["movieId"].tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    cap = 40
    base_set = set(result.base["movieId"])
    mod_set = set(result.modified["movieId"])
    label_rows = []
    for movie_id in union:
        b = min(int(base_rank[movie_id]), cap + 1)
        m = min(int(mod_rank[movie_id]), cap + 1)
        in_base, in_mod = movie_id in base_set, movie_id in mod_set
        if in_base and in_mod:
            color, alpha = "#6b7280", 0.55
        elif in_mod:
            color, alpha = "#0f766e", 1.0
        else:
            color, alpha = "#b91c1c", 1.0
        ax.plot([0, 1], [b, m], color=color, alpha=alpha, lw=1.6, marker="o", ms=4)
        if in_base != in_mod:
            label_rows.append([m, _short(simulator.movies.loc[movie_id, "title"], 28), color])

    label_rows.sort(key=lambda row: row[0])
    last_y = -10.0
    for y, label, color in label_rows[:6]:
        y = max(y, last_y + 3.2)
        ax.annotate(label, (1, y), xytext=(7, 0), textcoords="offset points",
                    fontsize=7, va="center", color=color)
        last_y = y
    ax.set_xlim(-0.15, 2.25)
    ax.set_ylim(cap + 4, 0.2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Baseline\n(hybrid)", "What-if"])
    ax.set_yticks([1, 5, 10, 15, 20, 30, 40])
    ax.set_ylabel("Rank among unseen movies")
    ax.set_title("Rank movement  (teal = new pick, red = dropped)",
                 fontsize=11, loc="left")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    shares = result.genre_share.head(8)
    x = np.arange(len(shares))
    ax.bar(x - 0.19, shares["Baseline share"] * 100, 0.38, label="Baseline",
           color="#9ca3af")
    ax.bar(x + 0.19, shares["What-if share"] * 100, 0.38, label="What-if",
           color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(shares["Genre"], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% of top-10 picks")
    ax.set_title("Genre mix of the picks", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig

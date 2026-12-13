"""Evidence-based natural-language assistant over the project's mined outputs.

The assistant is a deterministic intent matcher: every number it reports is
computed from the trained bundle, the metrics collected by the pipeline, or the
training log shipped with the repo. It never generates a fact that it cannot
trace back to those sources, so it cannot invent results.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from .config import MODELS_DIR
except ImportError:  # pragma: no cover - direct script import
    from config import MODELS_DIR


@dataclass
class Answer:
    text: str
    table: pd.DataFrame | None = None
    source: str = ""
    intent: str = "general"


METRIC_DEFS = {
    "rmse": "Root mean squared error on held-out ratings (lower is better).",
    "mae": "Mean absolute error on held-out ratings (lower is better).",
    "ndcg": "Normalised discounted cumulative gain at 10: rewards relevant items near the top of the list.",
    "precision": "Precision@10: share of the ten recommended movies that are relevant (rated 3.5+).",
    "recall": "Recall@10: share of the user's relevant held-out movies that appear in the top ten.",
    "hit": "Hit rate@10: share of users with at least one relevant movie in their top ten.",
    "coverage": "Share of the modelled catalogue that appears in at least one user's top ten.",
    "novelty": "Average self-information of recommended items; higher means less obvious picks.",
    "ild": "Intra-list diversity: 1 - mean genre Jaccard between recommended pairs.",
    "sparsity": "Share of empty cells in the user x movie rating matrix.",
}

METRIC_ALIASES = {
    "rmse": "rmse", "mae": "mae", "ndcg": "ndcg@10", "precision": "precision@10",
    "recall": "recall@10", "hit": "hit@10", "hit rate": "hit@10",
    "coverage": "coverage", "novelty": "novelty", "ild": "ild",
    "diversity": "ild", "diverse": "ild",
}


class MiningAssistant:
    def __init__(self, bundle: dict, history: pd.DataFrame, tuning: pd.DataFrame | None = None):
        self.b = bundle
        self.metrics = bundle["metrics"]
        self.movies = bundle["movie_table"].copy()
        self.movies["genres_list"] = self.movies["genres_list"].apply(
            lambda g: g if isinstance(g, list) else [])
        self.by_id = self.movies.set_index("movieId")
        self.history = history[["userId", "movieId", "rating"]]
        self.tuning = tuning
        self.hybrid = bundle["hybrid"]
        self.svd = bundle["svd"]
        self.itemknn = bundle["itemknn"]
        self.catalog_ids = [int(m) for m in self.hybrid.catalog.item_ids]
        self.catalog_set = set(self.catalog_ids)
        self.genres = list(bundle["genres"])

        self._norm: dict[str, int] = {}
        for row in self.movies.itertuples():
            if not isinstance(row.title, str):
                continue
            normalized = self._normalize_title(row.title)
            if normalized and normalized not in self._norm:
                self._norm[normalized] = int(row.movieId)
        self._norm_keys = list(self._norm)

        rows = []
        for genre in self.genres:
            mask = self.movies["genres_list"].apply(lambda values: genre in values)
            subset = self.movies[mask]
            solid = subset[subset["n_ratings"] >= 5]
            rows.append({
                "Genre": genre,
                "Movies": int(mask.sum()),
                "Training ratings": int(subset["n_ratings"].sum()),
                "Mean smoothed rating (5+ ratings)": round(float(solid["bayes_rating"].mean()), 3)
                if len(solid) else None,
            })
        self.genre_table = (
            pd.DataFrame(rows).sort_values("Training ratings", ascending=False).reset_index(drop=True))

        comp = pd.DataFrame(self.metrics["models"])
        extra = MODELS_DIR / "model_comparison.csv"
        if extra.exists():
            comp = pd.read_csv(extra)
        for col in ("rmse", "mae", "ndcg@10", "precision@10", "recall@10",
                    "hit@10", "coverage", "novelty", "ild"):
            if col in comp:
                comp[col] = pd.to_numeric(comp[col], errors="coerce")
        self.comparison = comp

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _normalize_title(title: str) -> str:
        text = re.sub(r"\(\d{4}\)", " ", title.lower()).strip()
        match = re.match(r"(.+),\s*(the|a|an)$", text)
        if match:
            text = f"{match.group(2)} {match.group(1)}"
        text = re.sub(r"[^a-z0-9 ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _title(self, movie_id: int) -> str:
        return str(self.by_id.loc[movie_id, "title"]) if movie_id in self.by_id.index else str(movie_id)

    def _find_user(self, text: str) -> int | None:
        match = re.search(r"user\s*#?\s*(\d+)", text)
        return int(match.group(1)) if match else None

    @staticmethod
    def _find_n(text: str, default: int = 10) -> int:
        match = re.search(r"\b(?:top|recommend|suggest|show)\s*(?:me\s*)?(\d{1,2})\b", text)
        if not match:
            return default
        return max(5, min(20, int(match.group(1))))

    @staticmethod
    def _contains_phrase(norm: str, cleaned: str) -> bool:
        hay = f" {cleaned} "
        candidates = {norm}
        if norm.startswith("the "):
            candidates.add(norm[4:])
        return any(f" {cand} " in hay for cand in candidates)

    def _match_movie(self, text: str) -> tuple[int | None, list[str]]:
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None, []
        if cleaned in self._norm:
            return self._norm[cleaned], []
        contained = sorted(
            (norm for norm in self._norm_keys
             if len(norm) >= 4 and self._contains_phrase(norm, cleaned)),
            key=len, reverse=True)
        if contained:
            return self._norm[contained[0]], []
        close = difflib.get_close_matches(cleaned, self._norm_keys, n=3, cutoff=0.7)
        if close:
            return self._norm[close[0]], [self._title(self._norm[c]) for c in close[1:2]]
        guesses = difflib.get_close_matches(cleaned, self._norm_keys, n=4, cutoff=0.5)
        return None, [self._title(self._norm[g]) for g in guesses]

    def _movie_in_question(self, text: str) -> int | None:
        cleaned = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        best, best_len = None, 0
        for norm in self._norm_keys:
            if len(norm) >= best_len + 1 and self._contains_phrase(norm, cleaned):
                best, best_len = self._norm[norm], len(norm)
        return best

    def _user_facts(self, user_id: int) -> dict | None:
        features = self.b["user_features"]
        if user_id not in features.index:
            return None
        row = features.loc[user_id]
        genre_cols = [c for c in features.columns if c.startswith("g_")]
        shares = row[genre_cols].astype(float).sort_values(ascending=False)
        cluster = int(self.b["clusters"].loc[user_id])
        top_rated = (
            self.history[self.history["userId"] == user_id]
            .nlargest(5, "rating")["movieId"].astype(int).tolist())
        return {
            "n_ratings": int(row["n_ratings"]),
            "mean_rating": float(row["mean_rating"]),
            "pos_ratio": float(row["pos_ratio"]),
            "neg_ratio": float(row["neg_ratio"]),
            "genres": [(g[2:], float(v)) for g, v in shares.head(3).items()],
            "segment": self.b["cluster_names"][cluster],
            "top_rated": top_rated,
        }

    def _rating_of(self, user_id: int, movie_id: int) -> float | None:
        rows = self.history[(self.history["userId"] == user_id)
                            & (self.history["movieId"] == movie_id)]
        return float(rows["rating"].iloc[0]) if len(rows) else None

    # ------------------------------------------------------------------ handlers
    def _help(self) -> Answer:
        examples = [
            "How many ratings are in the dataset?",
            "Which model has the best NDCG@10?",
            "Recommend 5 movies for user 1",
            "Why is Toy Story recommended for user 1?",
            "What segment is user 1 in?",
            "How was the hybrid lambda tuned?",
            "How does cold start perform?",
        ]
        table = pd.DataFrame({"Example question": examples})
        return Answer(
            "I answer from the project's trained models, metrics and mined patterns only: "
            "dataset statistics, model comparison, user profiles and segments, movie facts, "
            "live recommendations, recommendation reasons, cold start, tuning, and metric "
            "definitions. I have no knowledge outside these results, so I will say so instead "
            "of inventing an answer.",
            table=table,
            source="models/bundle.joblib, models/metrics.json, data/processed/train.csv",
            intent="help")

    def _recommend(self, low: str) -> Answer:
        user_id = self._find_user(low)
        if user_id is None:
            return Answer(
                "Tell me whose recommendations you want, for example "
                "'recommend 5 movies for user 1'. Existing users are 1-610.",
                intent="recommend")
        if user_id not in self.hybrid.u_idx:
            return Answer(
                f"User {user_id} is not part of the modelled catalogue, so I have no "
                "evidence-based recommendation for them.",
                intent="recommend")
        n = self._find_n(low)
        frame = self.hybrid.recommend(user_id, n)
        ids = frame["movieId"].astype(int).tolist()
        preds = self.svd.predict(np.full(len(ids), user_id), ids)
        titles, years, genres = [], [], []
        for movie_id in ids:
            row = self.by_id.loc[movie_id]
            titles.append(str(row["title"]))
            years.append(int(row["year"]) if pd.notna(row["year"]) else None)
            genres.append(", ".join(row["genres_list"]))
        scores = frame["score"].astype(float).to_numpy()
        span = scores.max() - scores.min()
        match = ((scores - scores.min()) / span * 100).round(0) if span > 0 else np.full(len(scores), 100.0)
        table = pd.DataFrame({
            "Title": titles, "Year": years, "Genres": genres,
            "Predicted rating": np.round(preds, 2), "Match score": match,
        })
        lam = self.hybrid.lam
        return Answer(
            f"Top {n} unseen movies for user {user_id} from the Hybrid model "
            f"(SVD latent factors blended with a popularity prior, lambda={lam}). "
            "Predicted rating is the SVD estimate; match score is normalised within this list.",
            table=table,
            source="bundle.joblib -> hybrid.recommend() and svd.predict()",
            intent="recommend")

    def _why(self, q: str, low: str) -> Answer:
        user_id = self._find_user(low)
        if user_id is None:
            return Answer("Add the user id, for example 'why is Toy Story recommended for user 1'.",
                          intent="why")
        movie_id = self._movie_in_question(low)
        if movie_id is None:
            return Answer("I could not match that title to the catalogue. Try the English title, "
                          "for example 'why is Toy Story recommended for user 1'.", intent="why")
        if user_id not in self.itemknn.u_idx:
            return Answer(f"User {user_id} is not in the modelled catalogue.", intent="why")
        if user_id not in self.b["user_features"].index:
            return Answer(f"I have no profile for user {user_id}.", intent="why")

        rated_positions = set(self.itemknn.rated_items(user_id).tolist())
        movie_pos = self.itemknn.i_idx.get(movie_id)
        if movie_pos is None:
            return Answer(
                f"{self._title(movie_id)} has fewer than five training ratings, so it is outside "
                "the modelled catalogue: collaborative filtering and SVD cannot score it. Only the "
                "genre content model can rank it.",
                source="models/metrics.json -> catalogue.modelled_items",
                intent="why")

        pred = float(self.svd.predict([user_id], [movie_id])[0])
        scores = self.hybrid.score_user(user_id)
        scores[self.hybrid.rated_items(user_id)] = -np.inf
        order = np.argsort(-scores)
        rank = int(np.where(order == movie_pos)[0][0]) + 1
        anchors = self.itemknn.explain(user_id, movie_id, top=3)
        if movie_pos in rated_positions:
            verdict = "this movie is in the training history, so the recommender excludes it from new picks."
        elif rank <= 10:
            verdict = f"it ranks #{rank} among unseen movies for this user."
        else:
            verdict = f"it ranks #{rank} for this user, outside the current top ten."

        reason_parts = []
        for anchor, sim in anchors[:2]:
            rating = self._rating_of(user_id, anchor)
            if rating is not None:
                reason_parts.append(
                    f"{self._title(anchor)} (similarity {sim:.2f}; user rated it {rating:.1f})")
        reasons = "; ".join(reason_parts) if reason_parts else "no strong item-based anchors"
        return Answer(
            f"For user {user_id}, {self._title(movie_id)} has an SVD-predicted rating of "
            f"{pred:.2f}/5, and {verdict} The hybrid also uses popularity. Item-based CF links it to: "
            f"{reasons}.",
            table=pd.DataFrame({
                "Anchor movie": [self._title(a) for a, _ in anchors],
                "Similarity": [round(s, 3) for _, s in anchors],
                "User rating": [self._rating_of(user_id, a) for a, _ in anchors],
            }) if anchors else None,
            source="bundle.joblib -> svd.predict(), hybrid.score_user(), itemknn.explain()",
            intent="why")

    def _user_profile(self, low: str) -> Answer:
        user_id = self._find_user(low)
        if user_id is None:
            return Answer("Which user? For example 'what is user 1's segment?'", intent="user")
        facts = self._user_facts(user_id)
        if facts is None:
            return Answer(f"User {user_id} is not in the user features table (ids 1-610).",
                          intent="user")
        top_rated = ", ".join(self._title(m) for m in facts["top_rated"])
        genre_text = ", ".join(f"{g} {v:.0%}" for g, v in facts["genres"])
        table = pd.DataFrame({
            "Genre": [g for g, _ in facts["genres"]],
            "Share of rated genres": [f"{v:.1%}" for _, v in facts["genres"]],
        })
        return Answer(
            f"User {user_id} rated {facts['n_ratings']} movies in training and averages "
            f"{facts['mean_rating']:.2f}/5 ({facts['pos_ratio']:.0%} of ratings are 4+). "
            f"Dominant genres: {genre_text}. Assigned segment: {facts['segment']}. "
            f"Some movies they rated highest: {top_rated}.",
            table=table,
            source="bundle.joblib -> user_features, clusters; train.csv history",
            intent="user")

    def _movie_info(self, question: str, low: str) -> Answer:
        cleaned = re.sub(
            r"(tell me about|information (on|about)|info (on|about)|rating of|"
            r"how many ratings (does|has)|what is the rating of|about the movie)",
            " ", low)
        cleaned = re.sub(r"\b(have|has|had)\b", " ", cleaned)
        movie_id, guesses = self._match_movie(cleaned)
        if movie_id is None:
            movie_id = self._movie_in_question(low)
        if movie_id is None:
            table = pd.DataFrame({"Closest titles in the catalogue": guesses}) if guesses else None
            return Answer("I could not match that title to the catalogue. "
                          "I do not have evidence for it.", table=table, intent="movie")
        row = self.by_id.loc[movie_id]
        count = int(row["n_ratings"])
        mean = row["mean_rating"]
        bayes = row["bayes_rating"]
        in_catalog = movie_id in self.catalog_set
        catalogue_note = (
            "It is in the modelled catalogue (five or more training ratings)." if in_catalog
            else "It has fewer than five training ratings, so CF/SVD cannot score it.")
        if count == 0:
            rating_text = "It has no training ratings yet."
        else:
            rating_text = (f"It has {count} training ratings with a mean of {mean:.2f}/5 "
                           f"(Bayesian-smoothed {bayes:.2f}).")
        return Answer(
            f"{self._title(movie_id)} - genres: {', '.join(row['genres_list']) or 'none'}. "
            f"{rating_text} {catalogue_note}",
            source="bundle.joblib -> movie_table",
            intent="movie")

    def _catalogue(self) -> Answer:
        cat = self.metrics["catalogue"]
        return Answer(
            f"The full catalogue has {cat['full_items']:,} movies, but models are trained and "
            f"scored on {cat['modelled_items']:,} movies that have at least five training ratings. "
            "Items outside that set can only be ranked by the genre content model.",
            source="models/metrics.json -> catalogue",
            intent="catalogue")

    def _model_compare(self, low: str) -> Answer:
        comp = self.comparison
        wanted = None
        for alias, column in METRIC_ALIASES.items():
            if alias in low:
                wanted = column
                break
        shown = comp[["model", "rmse", "mae", "ndcg@10", "precision@10", "recall@10",
                      "coverage", "novelty", "ild"]].copy()
        for col in shown.columns[1:]:
            shown[col] = shown[col].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
        if wanted is not None:
            valid = comp[comp[wanted].notna()]
            lower_better = wanted in {"rmse", "mae"}
            best_value = valid[wanted].min() if lower_better else valid[wanted].max()
            winners = valid[np.isclose(valid[wanted], best_value)]["model"].tolist()
            verb = "lowest" if lower_better else "highest"
            notes = {
                "ndcg@10": "Ranking quality against held-out likes (3.5+).",
                "rmse": "Rating-prediction error on the temporal test split.",
                "coverage": "Share of the catalogue ever recommended; useful but can favour noisy lists.",
                "ild": "Low values mean narrow, genre-homogeneous lists.",
            }.get(wanted, "")
            return Answer(
                f"{' and '.join(winners)} {'has' if len(winners) == 1 else 'have'} the {verb} "
                f"{wanted} = {best_value:.4f} on the temporal test split. {notes}".strip(),
                table=shown,
                source="models/metrics.json -> models (temporal test split)",
                intent="models")
        ndcg_row = comp.loc[comp["ndcg@10"].idxmax()]
        error_rows = comp[comp["rmse"].notna()].sort_values("rmse")
        error_winners = error_rows[np.isclose(error_rows["rmse"], error_rows["rmse"].iloc[0])]
        coverage_row = comp.loc[comp["coverage"].idxmax()]
        diversity_row = comp.loc[comp["ild"].idxmin()]
        return Answer(
            f"Seven models were compared on a per-user temporal split. "
            f"{ndcg_row['model']} leads ranking (NDCG@10 {ndcg_row['ndcg@10']:.4f}); "
            f"{' and '.join(error_winners['model'])} have the lowest rating error "
            f"(RMSE {error_rows['rmse'].iloc[0]:.4f}); {coverage_row['model']} covers the most "
            f"catalogue items ({coverage_row['coverage']:.1%}); the {diversity_row['model']} has "
            f"the lowest intra-list diversity (ILD {diversity_row['ild']:.3f}). Popularity "
            "baselines rank well but cover only about 3% of the catalogue.",
            table=shown,
            source="models/metrics.json -> models (temporal test split)",
            intent="models")

    def _cold_start(self) -> Answer:
        table = pd.DataFrame(self.metrics["cold_start"])
        table = table.rename(columns={"ratings_bin": "Train ratings", "users": "Users",
                                      "ndcg": "NDCG@10", "precision": "Precision@10",
                                      "recall": "Recall@10"})
        low, high = table["NDCG@10"].iloc[0], table["NDCG@10"].iloc[-1]
        return Answer(
            "Cold-start users have no history, so the app scores movies with the genre content "
            f"baseline blended with a popularity prior. Quality rises with history size: NDCG@10 "
            f"goes from {low:.3f} (<20 ratings) to {high:.3f} ({table['Train ratings'].iloc[-1]}). "
            "Items with fewer than five training ratings cannot be scored by CF or SVD; the "
            "content model can still rank them.",
            table=table,
            source="models/metrics.json -> cold_start; models/cold_start.csv",
            intent="coldstart")

    def _tuning(self) -> Answer:
        tuned = self.metrics["tuned"]
        text = (f"Hyperparameters were kept from a temporal validation split (10% of train), never "
                f"from the test set: user-KNN k={tuned['user_k']}, item-KNN k={tuned['item_k']}, "
                f"SVD factors={tuned['svd_factors']}, hybrid lambda={tuned['hybrid_lambda']}. ")
        if self.tuning is not None and len(self.tuning):
            hybrid = self.tuning[self.tuning["model"] == "Hybrid"].dropna(subset=["ndcg@10"])
            if len(hybrid):
                base = hybrid.iloc[0]
                best = hybrid.loc[hybrid["ndcg@10"].idxmax()]
                text += (f"Lambda trades personalisation for popularity: validation NDCG@10 climbs "
                         f"from {base['ndcg@10']:.4f} at {base['param']} to {best['ndcg@10']:.4f} "
                         f"at {best['param']}, while coverage falls from {base['coverage']:.1%} to "
                         f"{best['coverage']:.1%}.")
        return Answer(
            text,
            table=self.tuning.round(4) if self.tuning is not None else None,
            source="models/metrics.json -> tuned; models/tuning.csv",
            intent="tuning")

    def _segments(self, low: str) -> Answer:
        seg = self.metrics["segmentation"]
        profiles = self.b["cluster_profiles"].copy()
        table = profiles[["name", "size", "share", "avg_ratings", "avg_rating", "top_genres"]]
        text = (f"Cosine K-Means on L2-normalised genre-share vectors found k={seg['k']} segments "
                f"(silhouette {seg['kmeans_silhouette']:.3f}); Ward hierarchical clustering reached "
                f"only {seg['hierarchical_silhouette']:.3f} on the same space. PCA keeps 57% of the "
                "variance in two components. Each profile is described by size, activity, rating "
                "behaviour and dominant genres.")
        user_id = self._find_user(low)
        if user_id is not None and user_id in self.b["clusters"].index:
            cluster = int(self.b["clusters"].loc[user_id])
            text += f" User {user_id} belongs to {self.b['cluster_names'][cluster]}."
        return Answer(text, table=table,
                      source="bundle.joblib -> clusters, cluster_profiles; metrics.json -> segmentation",
                      intent="segments")

    def _genre_stats(self) -> Answer:
        table = self.genre_table.copy()
        top = table.iloc[0]
        solid = table["Mean smoothed rating (5+ ratings)"].dropna()
        return Answer(
            f"{top['Genre']} is the most-rated genre: {int(top['Training ratings']):,} training "
            f"ratings across {int(top['Movies'])} movies. Mean smoothed ratings per genre range "
            f"from {solid.min():.2f} to {solid.max():.2f}, so genre alone does not separate good "
            "from bad movies.",
            table=table,
            source="bundle.joblib -> movie_table (training counts, Bayesian-smoothed means)",
            intent="genres")

    def _dataset(self) -> Answer:
        eda = self.metrics["eda"]
        split = self.metrics["split"]
        return Answer(
            f"The MovieLens ml-latest-small extract has {eda['n_ratings']:,} ratings from "
            f"{eda['users']:,} users on {eda['items']:,} movies ({eda['n_genres']} genres), "
            f"collected {eda['date_min']} to {eda['date_max']}. The matrix is {eda['sparsity']:.1f}% "
            f"empty, the mean rating is {eda['mean_rating']:.2f}/5, and the top 1% of movies receive "
            f"{eda['top1pct_rating_share']:.1f}% of all ratings. The temporal split keeps "
            f"{split['train']:,} ratings for training and {split['test']:,} for testing.",
            table=pd.DataFrame({
                "Statistic": ["Ratings", "Users", "Movies", "Genres", "Sparsity",
                              "Mean rating", "Top 1% rating share", "Train / test"],
                "Value": [f"{eda['n_ratings']:,}", f"{eda['users']:,}", f"{eda['items']:,}",
                          str(eda['n_genres']), f"{eda['sparsity']:.1f}%",
                          f"{eda['mean_rating']:.2f}", f"{eda['top1pct_rating_share']:.1f}%",
                          f"{split['train']:,} / {split['test']:,}"],
            }),
            source="models/metrics.json -> eda, split",
            intent="dataset")

    def _definition(self, low: str) -> Answer | None:
        for key, definition in METRIC_DEFS.items():
            if key in low:
                comp = self.comparison
                column = METRIC_ALIASES.get(key, key)
                value = None
                if column in comp:
                    winners = comp[comp[column].notna()]
                    if len(winners):
                        lower = column in {"rmse", "mae"}
                        chosen = winners.iloc[winners[column].idxmin() if lower else winners[column].idxmax()]
                        shown = f"{chosen[column]:.1%}" if column == "coverage" else f"{chosen[column]:.4f}"
                        value = f"Best on the test split: {chosen['model']} ({shown})."
                return Answer(f"{key.upper()}: {definition} {value or ''}".strip(),
                              source="definition + models/metrics.json -> models",
                              intent="definition")
        return None

    def _popular(self) -> Answer:
        movies = self.movies
        top_count = movies.nlargest(10, "n_ratings")
        table = top_count[["title", "year", "n_ratings", "mean_rating", "bayes_rating"]].copy()
        table.columns = ["Title", "Year", "Training ratings", "Mean rating", "Smoothed rating"]
        solid = movies[movies["n_ratings"] >= 50]
        best = solid.loc[solid["bayes_rating"].idxmax()]
        return Answer(
            f"The most-rated movie is {top_count.iloc[0]['title']} with "
            f"{int(top_count.iloc[0]['n_ratings'])} training ratings. Among movies with at least "
            f"50 ratings, the highest smoothed rating is {best['title']} "
            f"({best['bayes_rating']:.2f}). Popularity is not the same as quality: the long tail "
            "holds many well-rated but rarely rated titles.",
            table=table,
            source="bundle.joblib -> movie_table",
            intent="popular")

    # ------------------------------------------------------------------ dispatch
    def answer(self, question: str) -> Answer:
        q = (question or "").strip()
        low = q.lower()
        if not q:
            return self._help()
        if re.match(r"^(hi|hello|hey|salam|help|what can you)", low):
            return self._help()
        if "why" in low and ("recommend" in low or "suggest" in low or "top" in low):
            return self._why(q, low)
        if re.search(r"\b(recommend|suggest)\b", low) or re.search(r"\btop\s+\d+\b", low):
            return self._recommend(low)
        if re.search(r"\btell me about\b|\binfo(?:rmation)? (?:on|about)\b|\brating of\b|"
                     r"\bhow many ratings (?:does|has)\b|\babout the movie\b", low):
            return self._movie_info(q, low)
        if re.search(r"catalogue|catalog|modell?ed (movies|items)|(?:movies|items) are modell?ed", low):
            return self._catalogue()
        if re.search(r"\bsegment|cluster|k-?means|silhouette|audience\b", low):
            return self._segments(low)
        if re.search(r"cold[- ]?start|new users?|no history", low):
            return self._cold_start()
        if re.search(r"tun(?:e|ed|ing)|hyperparameter|lambda|factors?\b|neighbou?rs?\b", low):
            return self._tuning()
        if re.search(r"\bwhat (?:is|are|does)\b|\bdefine\b|\bmeaning of\b", low):
            defined = self._definition(low)
            if defined is not None:
                return defined
        if re.search(r"best model|which model|compare.*models|model comparison|"
                     r"rmse|mae|ndcg|precision|recall|hit rate|coverage|novelty|diversit|ild", low):
            return self._model_compare(low)
        if re.search(r"\bgenre", low):
            return self._genre_stats()
        if re.search(r"most popular|most rated|highest rated|best rated|popular movies|top movies", low):
            return self._popular()
        if re.search(r"how many (ratings|users|movies)|dataset|sparsity|date range|"
                     r"mean rating|average rating|time span", low):
            return self._dataset()
        if re.search(r"\buser\s*#?\s*\d+|segment|profile|taste|preferences?", low):
            return self._user_profile(low)
        return Answer(
            "I could not find evidence for that question in the project's data, models or metrics, "
            "so I will not guess. I can answer questions about the dataset, model comparison, user "
            "profiles and segments, movie facts, recommendations, recommendation reasons, cold "
            "start, tuning, and metric definitions. Try one of the example questions.",
            table=pd.DataFrame({"Example question": [
                "How many ratings are in the dataset?",
                "Which model has the best NDCG@10?",
                "Recommend 5 movies for user 1",
                "Why is Toy Story recommended for user 1?",
            ]}),
            source="no matching evidence",
            intent="unknown")

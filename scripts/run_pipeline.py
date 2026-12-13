"""Run the full offline pipeline: EDA, segmentation, training, tuning, evaluation.

Outputs:
  data/processed/{train,test}.csv
  models/bundle.joblib        (models + metadata consumed by the Streamlit app)
  models/metrics.json, models/tuning.csv, models/model_comparison.csv
  reports/figures/*.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import eda
from src.config import (DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, RANDOM_STATE,
                        RELEVANT_RATING, TOP_K)
from src.data import catalog, clean, filter_evaluable, load_raw, relevance, temporal_split
from src.evaluation import cold_start_analysis, evaluate_ranking, evaluate_rating
from src.features import (build_genre_matrix, genre_names, movie_table,
                          user_features, user_genre_shares)
from src.recommenders import (BiasBaseline, ColdStartRecommender, ContentGenreRecommender,
                              HybridRecommender, ItemKNN, PopularityRecommender,
                              SVDRecommender, UserKNN, save_bundle)
from src import segments as seg


def log(msg: str, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:6.1f}s] {msg}", flush=True)


def main():
    np.random.seed(RANDOM_STATE)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    log("Loading and cleaning data")
    ratings_raw, movies_raw = load_raw()
    ratings, movies = clean(ratings_raw, movies_raw)

    log("Temporal per-user split")
    train, test = temporal_split(ratings)
    train.to_csv(DATA_PROCESSED / "train.csv", index=False)
    test.to_csv(DATA_PROCESSED / "test.csv", index=False)
    eval_test = filter_evaluable(test, train)
    rel = relevance(eval_test, threshold=RELEVANT_RATING)
    log(f"train={len(train):,} test={len(test):,} evaluable_test={len(eval_test):,} "
        f"users_with_relevant={len(rel)}")

    full_items = sorted(ratings["movieId"].unique())
    full_genres, gcols = build_genre_matrix(full_items, movies)

    log("EDA figures")
    eda_stats = eda.run_eda(ratings, movies, full_genres, full_items, gcols)
    eda_stats.update({
        "n_ratings": int(len(ratings)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "date_min": str(ratings["date"].min().date()),
        "date_max": str(ratings["date"].max().date()),
    })

    # ---------- segmentation ----------
    log("User segmentation")
    feats = user_features(train, movies)
    X, cluster_cols = seg.feature_matrix(feats)
    table_k, best_k = seg.choose_k(X)
    km = seg.fit_kmeans(X, best_k)
    labels = km.labels_
    hc = seg.compare_hierarchical(X, labels, best_k)
    log(f"best k={best_k} kmeans silhouette={hc['kmeans_silhouette']:.3f} "
        f"hierarchical={hc['hierarchical_silhouette']:.3f}")
    coords, evr = seg.pca_projection(X, labels)
    shares = user_genre_shares(feats)
    names, profiles = seg.name_clusters(feats, labels, shares)
    cluster_series = pd.Series(labels, index=feats.index, name="cluster")
    cluster_genres = shares.groupby(cluster_series).mean()
    cluster_genres.index = [f"C{c} {names[c]}" for c in cluster_genres.index]
    profiles.to_csv(MODELS_DIR / "segment_profiles.csv", index=False)
    table_k.to_csv(MODELS_DIR / "kmeans_k_selection.csv", index=False)
    saved = eda.segment_figures(table_k, best_k, coords, labels, names, feats,
                                cluster_genres, {})
    eda_stats["segmentation"] = {
        "k": int(best_k),
        "kmeans_silhouette": round(hc["kmeans_silhouette"], 3),
        "hierarchical_silhouette": round(hc["hierarchical_silhouette"], 3),
        "pca_explained": [round(float(v), 3) for v in evr],
        "segments": profiles.to_dict(orient="records"),
    }

    # ---------- models ----------
    model_items = sorted(train.groupby("movieId").size()[lambda s: s >= 5].index)
    log(f"Modelling catalogue: {len(model_items)} items with >=5 train ratings")
    item_pos = {m: i for i, m in enumerate(model_items)}
    genre_matrix, gcols_model = build_genre_matrix(model_items, movies)
    popularity_counts = train.groupby("movieId").size().reindex(model_items).fillna(0).to_numpy()

    users_all = sorted(train["userId"].unique())

    log("Training candidates")
    t = time.time()
    popularity = PopularityRecommender(users_all, model_items, train).fit()
    baseline = BiasBaseline(users_all, model_items, train).fit()
    log(f"  popularity+baseline {time.time() - t:.1f}s")

    t = time.time()
    userknn = UserKNN(users_all, model_items, train).fit(k=30)
    log(f"  user-knn {time.time() - t:.1f}s")

    t = time.time()
    itemknn = ItemKNN(users_all, model_items, train).fit(k=50)
    log(f"  item-knn {time.time() - t:.1f}s")

    t = time.time()
    svd = SVDRecommender(users_all, model_items, train).fit(n_factors=50)
    log(f"  svd {time.time() - t:.1f}s")

    content = ContentGenreRecommender(users_all, model_items, train, genre_matrix).fit()
    cold = ColdStartRecommender(content, popularity)

    # ---------- tuning on a temporal validation split ----------
    log("Tuning on temporal validation split (10% of train)")
    train_fit, valid = temporal_split(train, test_fraction=0.1)
    rel_valid = relevance(valid)
    genre_dense = genre_matrix.toarray()
    train_counts = train.groupby("userId").size()

    def ranking_agg(model, rel_set):
        _, agg = evaluate_ranking(model, rel_set, genre_dense, popularity_counts, k=TOP_K)
        return agg

    tuning_rows = []
    for k in [10, 30, 50]:
        m = UserKNN(users_all, model_items, train_fit).fit(k=k)
        r = evaluate_rating(m, valid)
        a = ranking_agg(m, rel_valid)
        tuning_rows.append({"model": "UserKNN", "param": f"k={k}", "rmse": r["rmse"],
                            "ndcg@10": a["ndcg@10"], "coverage": a["coverage"]})
        log(f"  userknn k={k}: rmse={r['rmse']:.4f} ndcg={a['ndcg@10']:.4f}")
    for k in [10, 30, 50, 100]:
        m = ItemKNN(users_all, model_items, train_fit).fit(k=k)
        r = evaluate_rating(m, valid)
        a = ranking_agg(m, rel_valid)
        tuning_rows.append({"model": "ItemKNN", "param": f"k={k}", "rmse": r["rmse"],
                            "ndcg@10": a["ndcg@10"], "coverage": a["coverage"]})
        log(f"  itemknn k={k}: rmse={r['rmse']:.4f} ndcg={a['ndcg@10']:.4f}")
    for f in [20, 50, 100]:
        m = SVDRecommender(users_all, model_items, train_fit).fit(n_factors=f)
        r = evaluate_rating(m, valid)
        a = ranking_agg(m, rel_valid)
        tuning_rows.append({"model": "SVD", "param": f"factors={f}", "rmse": r["rmse"],
                            "ndcg@10": a["ndcg@10"], "coverage": a["coverage"]})
        log(f"  svd f={f}: rmse={r['rmse']:.4f} ndcg={a['ndcg@10']:.4f}")

    partial = pd.DataFrame(tuning_rows)
    best_user_k = int(partial[partial.model == "UserKNN"].sort_values("ndcg@10").iloc[-1]["param"].split("=")[1])
    best_item_k = int(partial[partial.model == "ItemKNN"].sort_values("ndcg@10").iloc[-1]["param"].split("=")[1])
    best_f = int(partial[partial.model == "SVD"].sort_values("ndcg@10").iloc[-1]["param"].split("=")[1])

    val_svd = SVDRecommender(users_all, model_items, train_fit).fit(n_factors=best_f)
    val_pop = PopularityRecommender(users_all, model_items, train_fit).fit()
    best_lam, best_lam_ndcg = 0.0, -1.0
    for lam in [0.0, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0]:
        m = HybridRecommender(users_all, model_items, train_fit, val_svd, val_pop, lam=lam)
        a = ranking_agg(m, rel_valid)
        tuning_rows.append({"model": "Hybrid", "param": f"lambda={lam}", "rmse": np.nan,
                            "ndcg@10": a["ndcg@10"], "coverage": a["coverage"]})
        log(f"  hybrid lam={lam}: ndcg={a['ndcg@10']:.4f}")
        if a["ndcg@10"] > best_lam_ndcg:
            best_lam, best_lam_ndcg = lam, a["ndcg@10"]

    tuning = pd.DataFrame(tuning_rows).round(4)
    tuning.to_csv(MODELS_DIR / "tuning.csv", index=False)
    log(f"best params: user k={best_user_k}, item k={best_item_k}, "
        f"svd factors={best_f}, hybrid lambda={best_lam}")

    log("Refitting with tuned settings on the full training period")
    userknn = UserKNN(users_all, model_items, train).fit(k=best_user_k)
    itemknn = ItemKNN(users_all, model_items, train).fit(k=best_item_k)
    svd = SVDRecommender(users_all, model_items, train).fit(n_factors=best_f)
    hybrid = HybridRecommender(users_all, model_items, train, svd, popularity, lam=best_lam)

    # ---------- full evaluation ----------
    log("Full evaluation")
    models = {
        "Popularity baseline": popularity,
        "Bias baseline": baseline,
        "User-based CF": userknn,
        "Item-based CF": itemknn,
        "SVD matrix factorization": svd,
        "Hybrid SVD + Popularity": hybrid,
        "Genre content baseline": content,
    }
    comparison_rows = []
    per_user_best = None
    for name, model in models.items():
        row = {"model": name}
        if hasattr(model, "predict"):
            r = evaluate_rating(model, eval_test)
            row.update(rmse=r["rmse"], mae=r["mae"])
        pu, agg = evaluate_ranking(model, rel, genre_dense, popularity_counts, k=TOP_K)
        row.update({k: v for k, v in agg.items() if k != "users"})
        comparison_rows.append(row)
        if name == "Hybrid SVD + Popularity":
            per_user_best = pu
        log(f"  {name}: " + ", ".join(f"{k}={v:.4f}" for k, v in row.items()
                                      if isinstance(v, float)))
    comparison = pd.DataFrame(comparison_rows).round(4)
    comparison.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

    cold_table = cold_start_analysis(per_user_best, train_counts)
    cold_table.to_csv(MODELS_DIR / "cold_start.csv", index=False)

    # evaluation figures
    saved_eval = _evaluation_figures(comparison, tuning, cold_table, FIGURES_DIR)
    metrics = {
        "eda": {k: v for k, v in eda_stats.items() if k != "segmentation"},
        "segmentation": eda_stats.get("segmentation", {}),
        "split": {"train": int(len(train)), "test": int(len(test)),
                  "evaluable_test": int(len(eval_test)), "users_with_relevant": len(rel)},
        "tuned": {"user_k": best_user_k, "item_k": best_item_k,
                  "svd_factors": best_f, "hybrid_lambda": best_lam},
        "models": comparison_rows,
        "cold_start": cold_table.to_dict(orient="records"),
        "catalogue": {"full_items": len(full_items), "modelled_items": len(model_items)},
        "figures": {**saved, **saved_eval},
    }
    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=_json_default)

    log("Saving app bundle")
    movies_out = movie_table(train, movies)
    bundle = {
        "popularity": popularity,
        "baseline": baseline,
        "userknn": userknn,
        "itemknn": itemknn,
        "svd": svd,
        "hybrid": hybrid,
        "content": content,
        "coldstart": cold,
        "genres": gcols_model,
        "movie_table": movies_out,
        "clusters": cluster_series,
        "cluster_names": {int(k): v for k, v in names.items()},
        "cluster_profiles": profiles,
        "cluster_genres": cluster_genres,
        "user_features": feats,
        "metrics": metrics,
        "best_model": "hybrid",
    }
    save_bundle(MODELS_DIR / "bundle.joblib", **bundle)
    size_mb = (MODELS_DIR / "bundle.joblib").stat().st_size / 1e6
    log(f"bundle saved ({size_mb:.1f} MB)")

    summary = comparison[["model", "rmse", "mae", "ndcg@10", "precision@10", "recall@10",
                          "coverage", "novelty", "ild"]].round(4)
    print("\n=== Model comparison ===\n" + summary.to_string(index=False))
    print("\n=== Cold start ===\n" + cold_table.to_string(index=False))
    print("\n=== Segments ===\n" + profiles[["name", "size", "avg_ratings", "avg_rating", "top_genres"]].to_string(index=False))


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _evaluation_figures(comparison: pd.DataFrame, tuning: pd.DataFrame,
                        cold_table: pd.DataFrame, fig_dir: Path) -> dict:
    import matplotlib.pyplot as plt
    import seaborn as sns

    saved = {}
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    comp = comparison.dropna(subset=["rmse"])
    axes[0].barh(comp["model"], comp["rmse"], color="#4C72B0")
    axes[0].set_title("Rating error (lower is better)")
    axes[0].set_xlabel("RMSE")
    axes[0].invert_yaxis()
    order = comparison.sort_values("ndcg@10")
    axes[1].barh(order["model"], order["ndcg@10"], color="#55A868")
    axes[1].set_title("Ranking quality @10 (higher is better)")
    axes[1].set_xlabel("NDCG@10")
    fig.tight_layout()
    saved["fig_model_comparison"] = str(fig_dir / "19_model_comparison.png")
    fig.savefig(saved["fig_model_comparison"])
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
    for ax, mname in zip(axes, ["UserKNN", "ItemKNN", "SVD", "Hybrid"]):
        sub = tuning[tuning.model == mname]
        ax.plot(sub["param"], sub["ndcg@10"], marker="o", color="#C44E52", label="NDCG@10")
        if sub["rmse"].notna().any():
            ax2 = ax.twinx()
            ax2.plot(sub["param"], sub["rmse"], marker="s", color="#4C72B0", label="RMSE")
            ax2.set_ylabel("RMSE", color="#4C72B0")
        ax.set_title(mname)
        ax.tick_params(axis="x", rotation=30)
        ax.set_xlabel("Hyperparameter")
    axes[0].set_ylabel("NDCG@10", color="#C44E52")
    fig.suptitle("Hyperparameter tuning (validation split)", fontweight="bold")
    fig.tight_layout()
    saved["fig_tuning"] = str(fig_dir / "20_hyperparameter_tuning.png")
    fig.savefig(saved["fig_tuning"])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=cold_table, x="ratings_bin", y="ndcg", ax=ax, color="#8172B3")
    ax.set_title("Hybrid model: NDCG@10 by user activity (train ratings)")
    ax.set_xlabel("Ratings in training set")
    ax.set_ylabel("NDCG@10")
    for i, (_, row) in enumerate(cold_table.iterrows()):
        ax.text(i, row["ndcg"] + 0.002, f"n={int(row['users'])}", ha="center", fontsize=8)
    fig.tight_layout()
    saved["fig_cold_start"] = str(fig_dir / "21_cold_start_ndcg.png")
    fig.savefig(saved["fig_cold_start"])
    plt.close(fig)
    return saved


if __name__ == "__main__":
    main()

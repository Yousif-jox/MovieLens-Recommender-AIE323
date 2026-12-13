"""Exploratory analysis figures (saved as PNG) and key statistics."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse

from .config import FIGURES_DIR, RANDOM_STATE

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"


def _save(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def _shorten(title: str, n: int = 38) -> str:
    return title if len(title) <= n else title[: n - 1] + "…"


def run_eda(ratings: pd.DataFrame, movies: pd.DataFrame, genre_matrix: sparse.csr_matrix,
            item_ids: list[int], genre_cols: list[str], saved: dict | None = None) -> dict:
    saved = saved or {}
    stats: dict = {}
    rng = np.random.default_rng(RANDOM_STATE)
    movie_meta = movies.set_index("movieId")

    # 1. Rating value distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = ratings["rating"].value_counts().sort_index()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#4C72B0")
    ax.set_title("Rating value distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of ratings")
    ax.axvline(ratings["rating"].mean() - 0.5, color="#C44E52", ls="--", lw=1,
               label=f"Mean = {ratings['rating'].mean():.2f}")
    ax.legend()
    stats["mean_rating"] = round(float(ratings["rating"].mean()), 3)
    stats["pct_ge4"] = round(float((ratings["rating"] >= 4).mean() * 100), 1)
    saved["fig_rating_dist"] = _save(fig, "01_rating_distribution.png")

    # 2. Ratings per user
    per_user = ratings.groupby("userId").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(per_user, bins=np.logspace(np.log10(per_user.min()), np.log10(per_user.max()), 40),
            color="#55A868", edgecolor="white")
    ax.set_xscale("log")
    ax.set_title("Ratings per user (log scale)")
    ax.set_xlabel("Number of ratings per user")
    ax.set_ylabel("Number of users")
    ax.axvline(per_user.median(), color="#C44E52", ls="--", lw=1,
               label=f"Median = {per_user.median():.0f}")
    ax.legend()
    stats["users"] = int(ratings["userId"].nunique())
    stats["median_ratings_user"] = float(per_user.median())
    saved["fig_per_user"] = _save(fig, "02_ratings_per_user.png")

    # 3. Ratings per movie
    per_movie = ratings.groupby("movieId").size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(per_movie, bins=np.logspace(0, np.log10(per_movie.max()), 40),
            color="#C44E52", edgecolor="white")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Ratings per movie (long tail, log-log)")
    ax.set_xlabel("Number of ratings per movie")
    ax.set_ylabel("Number of movies")
    stats["items"] = int(ratings["movieId"].nunique())
    saved["fig_per_movie"] = _save(fig, "03_ratings_per_movie.png")

    # 4. Long-tail cumulative share
    ordered = per_movie.sort_values(ascending=False).to_numpy()
    cum_share = np.cumsum(ordered) / ordered.sum()
    pct_items = np.arange(1, len(ordered) + 1) / len(ordered)
    top1 = cum_share[max(int(0.01 * len(ordered)) - 1, 0)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(pct_items * 100, cum_share * 100, color="#4C72B0")
    ax.axvline(1, color="#C44E52", ls="--", lw=1)
    ax.annotate(f"Top 1% of movies → {top1 * 100:.0f}% of ratings",
                xy=(1, top1 * 100), xytext=(18, 55),
                arrowprops=dict(arrowstyle="->", color="#C44E52"), color="#C44E52")
    ax.set_title("Cumulative share of ratings (long-tail concentration)")
    ax.set_xlabel("Share of catalogue (%)")
    ax.set_ylabel("Cumulative share of ratings (%)")
    stats["top1pct_rating_share"] = round(float(top1) * 100, 1)
    saved["fig_long_tail"] = _save(fig, "04_long_tail.png")

    # 5. Sparsity sample
    popular = per_movie.sort_values(ascending=False).head(300).index.to_numpy()
    users_sample = rng.choice(per_user.index.to_numpy(), 150, replace=False)
    u_pos = {u: i for i, u in enumerate(users_sample)}
    i_pos = {m: i for i, m in enumerate(popular)}
    sub = ratings[ratings["userId"].isin(u_pos) & ratings["movieId"].isin(i_pos)]
    mat = np.zeros((len(users_sample), len(popular)))
    mat[sub["userId"].map(u_pos).to_numpy(), sub["movieId"].map(i_pos).to_numpy()] = 1
    sparsity = 1 - len(ratings) / (ratings["userId"].nunique() * ratings["movieId"].nunique())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.imshow(mat, aspect="auto", cmap="Blues", interpolation="nearest")
    ax.set_title("Interaction matrix sample (150 users × 300 popular movies)")
    ax.set_xlabel("Popular movies")
    ax.set_ylabel("Sampled users")
    stats["sparsity"] = round(float(sparsity) * 100, 2)
    saved["fig_sparsity"] = _save(fig, "05_sparsity_sample.png")

    # 6. Top-20 most rated movies
    top20 = per_movie.sort_values(ascending=False).head(20)
    labels = [_shorten(f"{movie_meta.loc[m, 'title']}") for m in top20.index]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    sns.barplot(x=top20.values, y=labels, ax=ax, color="#4C72B0")
    ax.set_title("Top 20 most rated movies")
    ax.set_xlabel("Number of ratings")
    ax.set_ylabel("")
    saved["fig_top_movies"] = _save(fig, "06_top_movies.png")

    # 7. Genre interaction counts
    genre_counts = pd.DataFrame({
        "genre": genre_cols,
        "count": np.asarray(genre_matrix.sum(axis=0)).ravel(),
    }).sort_values("count", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=genre_counts, x="count", y="genre", ax=ax, color="#8172B3")
    ax.set_title("Interactions per genre (multi-label)")
    ax.set_xlabel("Movie–genre associations in the catalogue")
    ax.set_ylabel("")
    stats["n_genres"] = int(genre_matrix.shape[1])
    saved["fig_genres"] = _save(fig, "07_genre_counts.png")

    # 8. Mean rating by genre
    movie_mean = ratings.groupby("movieId")["rating"].mean()
    item_means = np.array([movie_mean.get(m, np.nan) for m in item_ids])
    known = ~np.isnan(item_means)
    gmat = genre_matrix.tocsr()
    sums = np.asarray(gmat.T @ np.where(known, item_means, 0.0)).ravel()
    cnts = np.asarray(gmat.T @ known.astype(float)).ravel()
    gmean = pd.DataFrame({
        "genre": genre_cols,
        "mean_rating": np.divide(sums, np.maximum(cnts, 1)),
        "movies": cnts,
    }).sort_values("mean_rating", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.barh(gmean["genre"], gmean["mean_rating"], color="#4C72B0")
    for bar, n in zip(bars, gmean["movies"]):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2, f"{int(n)}",
                va="center", fontsize=7, color="#444")
    ax.invert_yaxis()
    ax.set_title("Average movie rating by genre (label = number of movies)")
    ax.set_xlim(2.5, 4.4)
    ax.set_xlabel("Mean rating")
    saved["fig_genre_rating"] = _save(fig, "08_genre_mean_rating.png")

    # 9. Ratings over time
    monthly = ratings.set_index("date").resample("QE").agg(count=("rating", "size"), mean=("rating", "mean"))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    axes[0].plot(monthly.index, monthly["count"], color="#4C72B0")
    axes[0].set_ylabel("Ratings")
    axes[0].set_title("Rating volume and average rating over time")
    axes[1].plot(monthly.index, monthly["mean"], color="#C44E52")
    axes[1].set_ylabel("Mean rating")
    axes[1].set_xlabel("Quarter")
    saved["fig_time"] = _save(fig, "09_ratings_over_time.png")

    # 10. Release year
    years = movie_meta["year"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(years, bins=np.arange(1900, 2020, 2), color="#55A868", edgecolor="white")
    ax.set_title("Movie release years in the catalogue")
    ax.set_xlabel("Release year")
    ax.set_ylabel("Number of movies")
    stats["median_year"] = float(np.nanmedian(years))
    saved["fig_years"] = _save(fig, "10_release_years.png")

    # 11. Popularity vs mean rating
    movie_stats = ratings.groupby("movieId")["rating"].agg(["count", "mean"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    hb = ax.hexbin(movie_stats["count"], movie_stats["mean"], gridsize=35, cmap="viridis",
                   bins="log", mincnt=1)
    ax.set_xscale("log")
    ax.set_title("Movie popularity vs mean rating (log x, hexbin)")
    ax.set_xlabel("Number of ratings")
    ax.set_ylabel("Mean rating")
    fig.colorbar(hb, ax=ax, label="log10(movies)")
    saved["fig_pop_rating"] = _save(fig, "11_popularity_vs_rating.png")

    # 12. User activity vs mean rating
    user_stats = ratings.groupby("userId")["rating"].agg(["count", "mean"])
    corr = user_stats["count"].corr(user_stats["mean"], method="spearman")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.scatterplot(x=user_stats["count"], y=user_stats["mean"], alpha=0.55, ax=ax,
                    color="#8172B3", s=22)
    ax.set_xscale("log")
    ax.set_title(f"User activity vs average rating (Spearman ρ = {corr:.2f})")
    ax.set_xlabel("Ratings per user")
    ax.set_ylabel("User mean rating")
    stats["activity_rating_spearman"] = round(float(corr), 2)
    saved["fig_user_activity"] = _save(fig, "12_user_activity_vs_rating.png")

    # 13. Correlation heatmap of user-level aggregates
    feats = pd.DataFrame({
        "n_ratings": user_stats["count"],
        "mean_rating": user_stats["mean"],
        "std_rating": ratings.groupby("userId")["rating"].std().fillna(0),
        "neg_ratio": ratings.groupby("userId")["rating"].apply(lambda s: (s <= 2).mean()),
    })
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    sns.heatmap(feats.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation of user-level behaviour features")
    saved["fig_user_corr"] = _save(fig, "13_user_feature_correlation.png")

    # 14. Bayesian shrinkage illustration
    bins = pd.cut(movie_stats["count"], [0, 5, 10, 25, 50, 100, 200, np.inf])
    grouped = movie_stats.groupby(bins, observed=True)["mean"].agg(["mean", "std", "count"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(np.arange(len(grouped)), grouped["mean"], yerr=grouped["std"] / np.sqrt(grouped["count"]),
                fmt="o-", color="#4C72B0", capsize=3)
    ax.axhline(ratings["rating"].mean(), color="#C44E52", ls="--", lw=1, label="Global mean")
    ax.set_xticks(np.arange(len(grouped)))
    ax.set_xticklabels([str(i) for i in grouped.index], rotation=20)
    ax.set_title("Mean rating by popularity bucket (mean ± s.e.)")
    ax.set_xlabel("Ratings per movie")
    ax.set_ylabel("Mean rating")
    ax.legend()
    saved["fig_shrinkage"] = _save(fig, "14_bayes_shrinkage.png")

    return stats


def segment_figures(table_k: pd.DataFrame, best_k: int, coords, labels, names: dict,
                    user_features: pd.DataFrame, cluster_genres: pd.DataFrame, saved: dict) -> dict:
    # K selection curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table_k["k"], table_k["silhouette"], marker="o", color="#4C72B0")
    ax.axvline(best_k, color="#C44E52", ls="--", lw=1, label=f"Best k = {best_k}")
    ax.set_title("K-Means model selection (silhouette score)")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette")
    ax.legend()
    saved["fig_k_selection"] = _save(fig, "15_kmeans_selection.png")

    # PCA scatter
    fig, ax = plt.subplots(figsize=(7.5, 5))
    palette = sns.color_palette("tab10", n_colors=len(names))
    for c in sorted(names):
        mask = labels == c
        ax.scatter(coords[mask, 0], coords[mask, 1], s=18, alpha=0.75,
                   color=palette[c], label=f"C{c}: {names[c]}")
    ax.set_title("User segments in PCA space")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.legend(fontsize=7, frameon=True)
    saved["fig_pca"] = _save(fig, "16_segments_pca.png")

    # Cluster genre heatmap
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    sns.heatmap(cluster_genres, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax,
                annot_kws={"size": 7}, cbar_kws={"label": "Avg. share of ratings"})
    ax.set_title("Genre preference profile per segment")
    ax.set_xlabel("")
    ax.set_ylabel("Segment")
    saved["fig_segment_genres"] = _save(fig, "17_segment_genres.png")

    # Cluster size + activity
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    sizes = pd.Series(labels).value_counts().sort_index()
    axes[0].bar([f"C{c}" for c in sizes.index], sizes.values, color="#4C72B0")
    axes[0].set_title("Segment sizes")
    axes[0].set_ylabel("Users")
    sns.boxplot(x=labels, y=user_features["n_ratings"], ax=axes[1], color="#55A868")
    axes[1].set_yscale("log")
    axes[1].set_title("Activity per segment (log)")
    axes[1].set_xlabel("Segment")
    axes[1].set_ylabel("Ratings per user")
    saved["fig_segment_sizes"] = _save(fig, "18_segment_sizes_activity.png")
    return saved

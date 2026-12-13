"""Streamlit deployment: MovieLens recommendations and audience segments."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommenders import load_bundle  # noqa: E402
from src.assistant import MiningAssistant  # noqa: E402
from src.whatif import FOCUS_GENRES, PRESETS, WhatIfSimulator, make_figure  # noqa: E402

st.set_page_config(page_title="MovieLens Audience Miner", page_icon="🎬", layout="wide")

PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B3", "#937860"]


@st.cache_resource(show_spinner="Loading trained models…")
def get_bundle():
    return load_bundle(ROOT / "models" / "bundle.joblib")


@st.cache_data(show_spinner=False)
def load_history():
    return pd.read_csv(ROOT / "data" / "processed" / "train.csv",
                       usecols=["userId", "movieId", "rating"])


@st.cache_data(show_spinner=False)
def load_test():
    return pd.read_csv(ROOT / "data" / "processed" / "test.csv",
                       usecols=["userId", "movieId", "rating"])


b = get_bundle()
movies = b["movie_table"].set_index("movieId")
title_of = movies["title"].to_dict()
genres_of = movies["genres_list"].to_dict()
year_of = movies["year"].to_dict()
clusters = b["clusters"]
cluster_names = b["cluster_names"]
features = b["user_features"]
metrics = b["metrics"]

catalog_ids = [int(m) for m in b["hybrid"].catalog.item_ids]
catalog_set = set(catalog_ids)
popular_order = (
    movies.loc[[m for m in catalog_ids if m in movies.index]]
    .sort_values("n_ratings", ascending=False)
    .index.tolist()
)


@st.cache_resource(show_spinner=False)
def get_assistant() -> MiningAssistant:
    tuning = pd.read_csv(ROOT / "models" / "tuning.csv")
    return MiningAssistant(get_bundle(), load_history(), tuning)


@st.cache_resource(show_spinner=False)
def get_whatif() -> WhatIfSimulator:
    return WhatIfSimulator(get_bundle(), load_history(), load_test())


def fmt_title(mid: int) -> str:
    title = title_of.get(mid, str(mid))
    year = year_of.get(mid)
    return f"{title}" + (f" — {int(year)}" if pd.notna(year) else "")


def genres_text(mid: int) -> str:
    items = genres_of.get(mid) or []
    return ", ".join(items) if isinstance(items, list) else str(items)


def user_label(uid: int) -> str:
    return f"User {uid} ({int(features.loc[uid, 'n_ratings'])} ratings)"


def predict_ratings(model_name: str, user_id: int, mids: list[int]) -> list[float | None]:
    model = b[model_name]
    if hasattr(model, "predict"):
        try:
            return list(model.predict(np.full(len(mids), user_id), mids))
        except Exception:
            return [None] * len(mids)
    return [None] * len(mids)


def explain_scores(rows: pd.DataFrame, user_id: int | None, algo: str) -> list[str]:
    reasons = []
    for mid in rows["movieId"]:
        if algo == "Item-based CF" and user_id is not None:
            anchors = b["itemknn"].explain(user_id, mid, top=1)
            if anchors:
                anchor, sim = anchors[0]
                reasons.append(f"Because you rated {title_of.get(anchor, anchor)} (similarity {sim:.2f})")
            else:
                reasons.append("Similar to movies in your history")
        elif algo == "User-based CF":
            reasons.append("Liked by users with taste similar to this user")
        elif algo == "SVD matrix factorization":
            reasons.append("Strong latent-factor match for this user")
        elif algo == "Hybrid (recommended)":
            reasons.append("Personalised SVD match, boosted by overall popularity")
        elif algo == "Genre content":
            reasons.append(f"Matches preferred genres: {genres_text(mid)}")
        else:
            reasons.append("Popular with the whole audience")
    return reasons


def recommendation_frame(algo: str, user_id: int | None, picks: dict[int, float], n: int) -> pd.DataFrame:
    if user_id is None:
        frame = b["coldstart"].recommend(picks, n)
    else:
        model_key = {
            "Hybrid (recommended)": "hybrid",
            "Item-based CF": "itemknn",
            "User-based CF": "userknn",
            "SVD matrix factorization": "svd",
            "Genre content": "content",
        }[algo]
        frame = b[model_key].recommend(int(user_id), n)
    frame = frame[frame["movieId"].isin(catalog_set)].copy()
    frame["Title"] = frame["movieId"].map(lambda m: title_of.get(m, str(m)))
    frame["Year"] = frame["movieId"].map(year_of).map(
        lambda y: int(y) if pd.notna(y) else None)
    frame["Genres"] = frame["movieId"].map(genres_text)
    pred_model = "svd" if algo == "Hybrid (recommended)" else {
        "Item-based CF": "itemknn", "User-based CF": "userknn",
        "SVD matrix factorization": "svd"}.get(algo)
    frame["Predicted rating"] = (
        predict_ratings(pred_model, user_id, frame["movieId"].tolist())
        if pred_model and user_id is not None else [None] * len(frame)
    )
    raw = frame["score"].astype(float)
    span = raw.max() - raw.min()
    frame["Match score"] = ((raw - raw.min()) / span * 100).round(0) if span > 0 else 100.0
    frame["Why"] = explain_scores(frame, user_id, algo)
    return frame[["Title", "Year", "Genres", "Predicted rating", "Match score", "Why", "movieId"]]


def top_genres(mids: list[int], k: int = 4) -> list[str]:
    counter: dict[str, int] = {}
    for m in mids:
        for g in genres_of.get(m, []) if isinstance(genres_of.get(m), list) else []:
            counter[g] = counter.get(g, 0) + 1
    return [g for g, _ in sorted(counter.items(), key=lambda x: -x[1])[:k]]


st.title("🎬 MovieLens Audience Miner")
st.caption("AIE323 Data Mining — collaborative filtering, hybrid ranking and preference-based audience segmentation "
           f"on {metrics['eda']['n_ratings']:,} ratings from {metrics['eda']['users']:,} users.")

tab_rec, tab_seg, tab_ins, tab_ai, tab_wi = st.tabs(
    ["Get recommendations", "Audience segments", "Data insights", "AI assistant", "What-if"])

# ----------------------------------------------------------------- recommendations
with tab_rec:
    left, right = st.columns([0.42, 0.58], gap="large")

    with left:
        mode = st.radio("Who is watching?", ["Existing MovieLens user", "New user (cold start)"],
                        horizontal=False)
        user_id = None
        picks: dict[int, float] = {}

        if mode == "Existing MovieLens user":
            user_id = st.selectbox("Select a user", sorted(clusters.index.tolist()),
                                   format_func=user_label)
            history = load_history()
            history = history[history["userId"] == user_id].nlargest(6, "rating")
            st.markdown("**Some movies this user rated highly**")
            for _, row in history.iterrows():
                mid = int(row["movieId"])
                st.markdown(f"- {title_of.get(mid, mid)} — ⭐ {row['rating']:.1f}")

            seg_id = int(clusters.loc[user_id]) if user_id in clusters.index else None
            if seg_id is not None:
                st.info(f"Audience segment: **{cluster_names[seg_id]}**")
        else:
            st.markdown("**Rate a few movies you enjoyed** (at least 1, up to 8). "
                        "Cold-start mode blends genre similarity with popularity.")
            selected = st.multiselect(
                "Search the catalogue",
                options=popular_order,
                format_func=fmt_title,
                max_selections=8,
                placeholder="Type a movie title…",
            )
            for mid in selected:
                picks[mid] = st.slider(fmt_title(mid), 0.5, 5.0, 4.0, 0.5)
            if not selected:
                st.warning("Pick at least one movie to receive recommendations.")

    with right:
        if mode == "Existing MovieLens user":
            algo = st.radio("Algorithm", ["Hybrid (recommended)", "Item-based CF", "User-based CF",
                                          "SVD matrix factorization", "Genre content"], horizontal=True)
        else:
            algo = "Genre content"
            st.caption("New-user mode uses the genre content baseline + popularity prior.")
        n = st.slider("Number of recommendations", 5, 20, 10)

        ready = (mode == "Existing MovieLens user") or bool(picks)
        recs = pd.DataFrame()
        rec_error = None
        if ready:
            try:
                recs = recommendation_frame(algo, user_id, picks, n)
            except Exception as exc:  # pragma: no cover - defensive UI path
                rec_error = exc

    if not ready:
        st.info("Rate at least one movie on the left to see recommendations.")
    elif rec_error is not None:
        st.error(f"Could not generate recommendations: {rec_error}")
    elif len(recs):
        st.markdown(f"**Top {n} picks**")
        show_cols = ["Title", "Year", "Genres"]
        if recs["Predicted rating"].notna().any():
            show_cols.append("Predicted rating")
        show_cols += ["Match score", "Why"]
        st.dataframe(
            recs[show_cols], hide_index=True, use_container_width=True, height=420,
            column_config={
                "Title": st.column_config.TextColumn(width=270),
                "Year": st.column_config.NumberColumn(width=60),
                "Genres": st.column_config.TextColumn(width=230),
                "Predicted rating": st.column_config.NumberColumn(format="%.2f", width=110),
                "Match score": st.column_config.NumberColumn(format="%.0f", width=100),
                "Why": st.column_config.TextColumn(width=470),
            },
        )
        fig, ax = plt.subplots(figsize=(12, 3.0))
        ax.barh(recs["Title"].str.slice(0, 40)[::-1], recs["Match score"][::-1],
                color=PALETTE[0])
        ax.set_xlabel("Match score (0–100, relative within this list)")
        ax.set_title("Recommendation strength")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Matching genres: " + ", ".join(top_genres(recs["movieId"].tolist())))
        st.download_button("Download recommendations (CSV)",
                           recs.drop(columns=["movieId"]).to_csv(index=False),
                           file_name="recommendations.csv", mime="text/csv")
    else:
        st.warning("No recommendations could be generated for this selection.")

# --------------------------------------------------------------------- segments
with tab_seg:
    seg = metrics["segmentation"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Segments (k)", seg.get("k", "—"))
    c2.metric("K-Means silhouette", seg.get("kmeans_silhouette", "—"))
    c3.metric("Hierarchical silhouette", seg.get("hierarchical_silhouette", "—"))
    c4.metric("Users segmented", f"{len(clusters):,}")

    profiles = b["cluster_profiles"].copy()
    for col in ["avg_ratings", "avg_rating", "pos_ratio", "neg_ratio"]:
        if col in profiles:
            profiles[col] = profiles[col].round(2)
    st.markdown("**Segment profiles** — clustered on genre-preference profiles (cosine K-Means), "
                "described with activity and rating behaviour.")
    st.dataframe(profiles[["name", "size", "share", "avg_ratings", "avg_rating", "top_genres"]],
                 hide_index=True, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        sizes = pd.Series(clusters).value_counts().sort_index()
        names = [cluster_names[int(i)] for i in sizes.index]
        # Altair 5.x cannot be imported on Python 3.14 (Streamlit Cloud), so draw with matplotlib.
        fig, ax = plt.subplots(figsize=(4.6, 2.6))
        ax.barh(names[::-1], sizes.values[::-1], color=PALETTE[0])
        ax.set_xlabel("Users")
        ax.set_title("Users per segment")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with col_b:
        st.markdown("**Genre preference by segment**")
        heat = b["cluster_genres"].copy()
        labels = []
        for raw in heat.index:
            cid = int(str(raw).split(" ")[0].lstrip("C"))
            labels.append(f"C{cid}: {cluster_names[cid]}")
        heat.index = labels
        fig, ax = plt.subplots(figsize=(7, 2.6))
        im = ax.imshow(heat.values, aspect="auto", cmap="YlGnBu")
        ax.set_xticks(range(heat.shape[1]))
        ax.set_xticklabels(heat.columns, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(heat.shape[0]))
        ax.set_yticklabels(heat.index, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Share")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if mode == "Existing MovieLens user" and user_id in clusters.index:
        st.success(f"Selected user {user_id} belongs to **{cluster_names[int(clusters.loc[user_id])]}**.")

# ---------------------------------------------------------------------- insights
with tab_ins:
    eda = metrics["eda"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ratings", f"{eda['n_ratings']:,}")
    c2.metric("Users / movies", f"{eda['users']:,} / {eda['items']:,}")
    c3.metric("Matrix sparsity", f"{eda['sparsity']:.1f}%")
    c4.metric("Top 1% movies' share", f"{eda['top1pct_rating_share']:.0f}%")

    comp = pd.DataFrame(metrics["models"])
    st.markdown("**Model comparison on the temporal test split**")
    shown = comp[["model", "rmse", "mae", "ndcg@10", "precision@10", "recall@10",
                  "coverage", "novelty", "ild"]].copy()
    st.dataframe(shown.round(3), hide_index=True, use_container_width=True)

    fig_paths = [("01_rating_distribution.png", "Ratings are positive-skewed: most users rate 3–5."),
                 ("04_long_tail.png", "Ratings follow a long tail — a few titles dominate."),
                 ("20_hyperparameter_tuning.png", "Tuning on the temporal validation split."),
                 ("21_cold_start_ndcg.png", "Recommendation quality improves with user history.")]
    cols = st.columns(2)
    for i, (name, caption) in enumerate(fig_paths):
        path = ROOT / "reports" / "figures" / name
        if path.exists():
            with cols[i % 2]:
                st.image(str(path), caption=caption, use_container_width=True)

# -------------------------------------------------------------------- assistant
with tab_ai:
    st.markdown(
        "**Smart data-mining assistant** — every answer is computed live from the shipped "
        "bundle, the collected metrics and the training log. When the evidence is missing, "
        "it says so instead of inventing a result.")
    assistant = get_assistant()
    if "ai_messages" not in st.session_state:
        st.session_state.ai_messages = []

    examples = [
        "How many ratings are in the dataset?",
        "Which model has the best NDCG@10?",
        "Recommend 5 movies for user 1",
        "Why is Shawshank Redemption recommended for user 1?",
        "What segment is user 1 in?",
        "How was the hybrid lambda tuned?",
    ]
    ex_cols = st.columns(3)
    clicked = None
    for i, question in enumerate(examples):
        if ex_cols[i % 3].button(question, key=f"ai_example_{i}", use_container_width=True):
            clicked = question

    for turn in st.session_state.ai_messages:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"].text)
            table = turn["answer"].table
            if table is not None and len(table):
                st.dataframe(table, hide_index=True, use_container_width=True)
            if turn["answer"].source:
                st.caption(f"Evidence: {turn['answer'].source}")

    if clicked:
        st.session_state.ai_messages.append(
            {"question": clicked, "answer": assistant.answer(clicked)})
        st.rerun()

    typed = st.chat_input("Ask about the dataset, the models, a segment or a user…")
    if typed:
        st.session_state.ai_messages.append(
            {"question": typed, "answer": assistant.answer(typed)})
        st.rerun()

    if not st.session_state.ai_messages:
        st.caption("Pick an example above or type your own question.")

# ---------------------------------------------------------------------- what-if
with tab_wi:
    st.markdown(
        "**What-if simulator** — change the popularity weight or add a genre preference and "
        "re-run the trained scoring function on the same catalogue. Baseline is the current "
        "hybrid model; the held-out NDCG uses the temporal test split.")
    simulator = get_whatif()
    wi_left, wi_right = st.columns([0.34, 0.66], gap="large")

    with wi_left:
        wi_defaults = {"wi_lam": float(b["hybrid"].lam), "wi_strength": 1.0, "wi_n": 10}
        wi_defaults.update({f"wi_g_{genre}": 0.0 for genre in FOCUS_GENRES})
        for key, value in wi_defaults.items():
            st.session_state.setdefault(key, value)

        wi_user = st.selectbox("User", sorted(clusters.index.tolist()),
                               format_func=user_label, key="wi_user")
        st.markdown("**Presets**")
        preset_cols = st.columns(3)
        for i, (name, preset) in enumerate(PRESETS.items()):
            if preset_cols[i].button(name, key=f"wi_preset_{i}", use_container_width=True):
                st.session_state.wi_lam = float(preset["lam"])
                st.session_state.wi_strength = float(preset["strength"])
                for genre in FOCUS_GENRES:
                    st.session_state[f"wi_g_{genre}"] = float(
                        preset["genres"].get(genre, 0.0))
                st.rerun()
        wi_lam = st.slider("Popularity weight (lambda)", 0.0, 6.0, step=0.5,
                           key="wi_lam")
        wi_strength = st.slider("Content strength (gamma)", 0.0, 3.0, step=0.25,
                                key="wi_strength")
        st.markdown("**Genre emphasis** (−1 avoid, +1 prefer)")
        wi_weights: dict[str, float] = {}
        genre_cols = st.columns(2)
        for i, genre in enumerate(FOCUS_GENRES):
            wi_weights[genre] = genre_cols[i % 2].slider(
                genre, -1.0, 1.0, step=0.25, key=f"wi_g_{genre}")
        wi_n = st.slider("List length", 5, 20, key="wi_n")

    with wi_right:
        try:
            wi_result = simulator.simulate(wi_user, lam=wi_lam, genre_weights=wi_weights,
                                           strength=wi_strength, n=wi_n)
        except Exception as exc:  # pragma: no cover - defensive UI path
            st.error(f"Could not run the simulation: {exc}")
        else:
            s = wi_result.summary
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Picks changed", f"{s['changed']} / {wi_n}")
            m2.metric("Mean popularity", f"{s['mean_pop_mod']:.0f}",
                      delta=f"{s['mean_pop_mod'] - s['mean_pop_base']:+.0f}",
                      help="Mean training ratings of the picks (baseline vs what-if).")
            if s["ndcg_mod"] is not None:
                m3.metric("NDCG@10 (held-out)", f"{s['ndcg_mod']:.3f}",
                          delta=f"{s['ndcg_mod'] - s['ndcg_base']:+.3f}")
            else:
                m3.metric("NDCG@10 (held-out)", "n/a")
            m4.metric("Picks kept", f"{s['overlap']} / {wi_n}")

            show_cols = ["Title", "Predicted rating"]
            t1, t2 = st.columns(2, gap="medium")
            with t1:
                st.markdown("**Baseline** (hybrid)")
                st.dataframe(wi_result.base[show_cols], hide_index=True,
                             use_container_width=True, height=360,
                             column_config={
                                 "Title": st.column_config.TextColumn(width=250),
                                 "Predicted rating": st.column_config.NumberColumn(format="%.2f"),
                             })
            with t2:
                st.markdown("**What-if**")
                st.dataframe(wi_result.modified[show_cols], hide_index=True,
                             use_container_width=True, height=360,
                             column_config={
                                 "Title": st.column_config.TextColumn(width=250),
                                 "Predicted rating": st.column_config.NumberColumn(format="%.2f"),
                             })

            fig = make_figure(wi_result, simulator, wi_n)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.info(wi_result.interpretation)

st.divider()
st.caption("Trained offline on MovieLens ml-latest-small (GroupLens). "
           "Scores are model outputs, not user judgements; see the report for limitations.")

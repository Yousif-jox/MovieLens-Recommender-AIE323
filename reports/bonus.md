# Bonus features: smart assistant and what-if analysis

Two extensions were added on top of the deployed project. Both use the same
trained bundle, the same held-out temporal split and the same mined segments as
the main app, so nothing is re-implemented or hard-coded.

- **Smart data-mining assistant** (`src/assistant.py`) — a deterministic,
  evidence-based question-answering engine.
- **What-if simulator** (`src/whatif.py`) — an interactive re-scorer over the
  fused hybrid model with live comparison of the baseline and the modified list.

Reproduce every check below with:

```bash
python scripts/verify_bonus.py
```

The script recomputes the expected values from `models/bundle.joblib`,
`models/metrics.json`, `models/model_comparison.csv`, `models/tuning.csv` and
`data/processed/test.csv`, compares them with the assistant's answers and the
simulator's output, and exits non-zero on any mismatch. Latest run: **18/18
checks passed**.

## 1. Smart data-mining assistant

The assistant maps a question to an intent, then answers by computing the value
from project artefacts (never from an external model or memory). Each answer
carries a table when useful and an `Evidence:` caption naming its source. If the
question cannot be grounded in the project, it refuses instead of guessing.

| # | Question asked in the app | Where the answer comes from | Verified answer | Match |
|---|---|---|---|---|
| 1 | How many ratings are in the dataset? | `metrics.json → eda, split` | 100,836 ratings, 610 users, 9,724 movies, 19 genres, 98.3% sparse, 1996-03-29 → 2018-09-24 | ✅ |
| 2 | Which model has the best NDCG@10? | `model_comparison.csv` | Hybrid SVD + Popularity, NDCG@10 = 0.0804, plus the full comparison table | ✅ |
| 3 | Recommend 5 movies for user 1 | live `hybrid.recommend(1, 5)` + `svd.predict` | Identical IDs and order to the model call used by the main app | ✅ |
| 4 | Why is Shawshank Redemption recommended for user 1? | `svd.predict`, `hybrid.score_user`, `itemknn.explain` | SVD 5.00/5, rank #1 of 3,038 unseen, item anchors with similarities | ✅ |
| 5 | What segment is user 1 in? | bundle `clusters`, `cluster_names` | Action & Adventure Fans (same as the segments tab) | ✅ |
| 6 | How many movies are modelled? | `metrics.json → catalogue` | 3,038 of 9,724 movies (≥ 5 training ratings) | ✅ |
| 7 | How does cold start perform? | `metrics.json → cold_start` | NDCG@10 0.041 (<20 ratings) → 0.133 (100+), four bins | ✅ |
| 8 | What does coverage mean? | metric glossary + comparison table | Definition plus the best model (Item-based CF, 52.1%) | ✅ |
| 9 | How was the hybrid tuned? | `metrics.json → tuned`, `tuning.csv` | k=10 / k=10 / 50 factors / λ=3.0; λ sweep from 0.0212 to 0.0384 with coverage 5.8% → 3.0% | ✅ |
| 10 | Who directed Inception? | no project evidence | Refuses: "I could not find evidence… so I will not guess." | ✅ |

Guardrails:

- Answers are computed from the bundle at request time, so they cannot drift
  from the main app's recommendations.
- Metric questions first check a glossary; when the question contains no known
  metric the assistant falls through to the other evidence handlers.
- Movie titles are matched on normalised phrases (case, punctuation, `"X, The"`
  ordering, optional leading article) with a fuzzy fallback; ambiguous or
  unknown titles return "no evidence" rather than a wrong movie.

## 2. What-if analysis

Baseline score (exactly the deployed hybrid):

```
z(SVD) + lambda * z(popularity)
```

Modified score:

```
z(SVD) + lambda_slider * z(popularity) + gamma * z(M @ e)
```

`M` is the trained item × genre matrix (L2-normalised rows) from the genre
content model; `e` is the L2-normalised vector of six genre sliders
(Action, Comedy, Drama, Sci-Fi, Romance, Horror, each −1 … +1). Rated movies are
masked out exactly as in the model. With the default λ and zero emphasis the
modified list is identical to the hybrid (`10/10` overlap), which the verifier
asserts against `hybrid.recommend`.

Every scenario compares:

- which picks changed and overlap@10,
- mean training popularity of the picks,
- mean SVD-predicted rating,
- held-out NDCG@10 (test ratings ≥ 3.5, catalogue items only),
- genre mix of the top-10,
- a rank-movement and genre-share figure plus an auto-written interpretation.

### Scenarios demonstrated (user 1, 186 training ratings, 36 relevant test movies)

| Scenario | Settings | Picks kept | Mean popularity | NDCG@10 | Genre shift |
|---|---|---|---|---|---|
| Baseline | λ = 3.0, no emphasis | 10/10 (identity) | 197 | 0.249 | — |
| Action over romance | λ = 3.0, γ = 1.5, Action +1, Romance −1 | 6/10 | 197 → 174 | 0.249 → 0.238 | Action 20% → 60% |
| Ignore popularity | λ = 0.0 | 1/10 | 197 → 79 | 0.249 → 0.069 | Drama 50% → 70%, Fantasy −40% |
| Sci-Fi night | λ = 3.0, γ = 2.5, Sci-Fi +1, Horror −1 | 1/10 | 197 → 133 | 0.249 → 0.324 | Sci-Fi 10% → 100% |

Interpretation:

- Removing the popularity prior pushes the list towards SVD's niche favourites:
  the picks become much less popular and, for this user, held-out NDCG drops.
  This mirrors the aggregate result that popularity is hard to beat on small
  MovieLens.
- Adding a genre emphasis works as intended: the requested genre dominates the
  top-10 (Action 60%, Sci-Fi 100%) and the list moves away from safe titles.
  For this particular user the Sci-Fi shift happens to improve held-out NDCG;
  one user is not evidence of a general effect.
- The identity preset (default λ, zero emphasis) reproduces the deployed hybrid
  exactly, which validates the simulator's scoring path.

**Model predictions do not establish causation.** The simulator shows how the
trained scoring function re-ranks the catalogue under changed inputs. It does
not claim that changing a real user's taste would cause these rating or
engagement outcomes, and the held-out NDCG of a single user is noisy.

## Files

```
src/assistant.py        intent router + evidence-based answer engine
src/whatif.py           simulator, presets, interpretation and figure
scripts/verify_bonus.py 18 automated checks (assistant + what-if)
app/streamlit_app.py    "AI assistant" and "What-if" tabs
reports/bonus.md        this document
```

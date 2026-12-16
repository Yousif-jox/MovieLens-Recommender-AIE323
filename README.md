# MovieLens Recommender & Audience Mining

**AIE323 Data Mining — Project 5: Movie Recommendation & Audience Mining**

**Live app:** https://movielens-recommender-aie323-kzngcjg4u2hngyotvxshzh.streamlit.app/

We built a movie recommender on the MovieLens `ml-latest-small` dataset and mined the
audience behind it. The project covers the full data-mining cycle: understanding and
cleaning the data, EDA, feature engineering, user segmentation, seven recommendation
models (two baselines), offline evaluation, and a deployed Streamlit app that
returns real recommendations for a chosen user or for a new user with no history.

The app also ships the two bonus extensions: an evidence-based AI assistant that
answers questions about the data, models and segments, and a what-if simulator that
re-scores the catalogue under new popularity weights and genre preferences. See
[`reports/bonus.md`](reports/bonus.md) for the verified questions and scenarios.

## Dataset

- **Source:** [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/), GroupLens Research
- **Size:** 100,836 ratings, 610 users, 9,724 movies, 19 genres, ratings from 1996-03-29 to 2018-09-24
- **Ratings:** explicit, 0.5–5 in half-star steps
- **Sparsity:** 98.3% of the user–item matrix is empty
- The `ml-latest-small` folder goes in `data/raw/ml-latest-small/` (see Setup).

## Results

Evaluated on a per-user temporal split: the last 20% of each user's ratings form the
test set, so the models only ever see earlier ratings at training time. Ranking is
measured on the full catalogue, top-10, with a test rating ≥ 3.5 counted as relevant.

| Model | RMSE | NDCG@10 | P@10 | R@10 | Hit@10 | Coverage | Novelty |
|---|---|---|---|---|---|---|---|
| Popularity baseline | – | 0.0736 | 0.0651 | 0.0523 | 0.3492 | 3.2% | 8.45 |
| Bias baseline | 0.9535 | 0.0282 | 0.0242 | 0.0183 | 0.1898 | 2.7% | 10.59 |
| User-based CF (k=10) | 0.9795 | 0.0179 | 0.0186 | 0.0197 | 0.1644 | 44.6% | 11.14 |
| Item-based CF (k=10) | 0.9964 | 0.0292 | 0.0302 | 0.0326 | 0.2339 | 52.1% | 10.96 |
| SVD (50 factors) | 0.9124 | 0.0459 | 0.0400 | 0.0243 | 0.2525 | 6.5% | 10.26 |
| **Hybrid SVD + Popularity (λ=3.0)** | **0.9124** | **0.0804** | **0.0714** | **0.0566** | **0.3729** | 3.5% | 8.50 |
| Genre content baseline | – | 0.0157 | 0.0156 | 0.0118 | 0.1288 | 51.4% | 12.14 |

What the numbers say:

- The popularity baseline is strong on this small, dense-per-user dataset. Personalized
  models that ignore popularity lose to it on ranking, which is an honest and expected
  result on small MovieLens.
- Blending SVD scores with popularity (per-user z-score, λ=3.0) beats every single model
  on NDCG, precision, recall and hit rate, while keeping SVD's rating accuracy.
- Coverage shows the other side of the story: item-based CF and the content model cover
  over 50% of the catalogue but rank worse, while the hybrid concentrates on a narrow
  set of safe items.
- Cold-start users (fewer than 20 training ratings) get NDCG 0.041, users with 100+
  ratings get 0.133 — personalization clearly needs history.

Segmentation (KMeans on L2-normalised genre-share vectors, k=3, silhouette 0.328):

| Segment | Users | Avg ratings | Avg rating | Top genres |
|---|---|---|---|---|
| Action & Adventure Fans | 234 | 116.0 | 3.71 | Action, Adventure, Sci-Fi |
| Drama & Crime Fans | 232 | 131.1 | 3.68 | Drama, Crime, Thriller |
| Critical Comedy & Romance Fans | 144 | 160.6 | 3.54 | Comedy, Romance, Children |

The third group rates the most movies but gives the lowest average score — they are the
"critical" audience. Hierarchical clustering (Ward) was compared on the same space and
reached a lower silhouette (0.226), so KMeans was kept.

## Project structure

```
MovieLens-Recommender-AIE323/
├── app/streamlit_app.py          # deployed app: recommendations, segments, insights, assistant, what-if
├── data/
│   ├── raw/ml-latest-small/      # ratings.csv, movies.csv, tags.csv, links.csv
│   └── processed/                # train.csv, test.csv (created by the pipeline)
├── models/                       # bundle.joblib + metric/tuning CSVs
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_preprocessing_segmentation.ipynb
│   └── 03_recommenders_evaluation.ipynb
├── reports/
│   ├── figures/                  # 26 figures: EDA, models, bonus tabs, deployed home
│   ├── report.pdf                # concise project report (with live URL and bonus sections)
│   ├── presentation.pptx         # 17 slides (including bonus assistant and what-if slides)
│   ├── study_guide.pdf           # 2-page Arabic exam/defense cheat sheet (parts + Q&A)
│   ├── course_study_guide_ar.pdf # 6-page Arabic complete course study guide (all AIE323 topics linked to the project)
│   ├── judy_segmentation_code.pdf # 6-page Arabic segmentation code walkthrough (src/segments.py + related files)
│   ├── project_summary_ar.pdf    # 4-page Arabic full project summary for the whole team
│   ├── project_summary_en.pdf    # 4-page English full project summary for the whole team
│   ├── team_cards/               # 6 two-page Arabic prep cards (one per member)
│   ├── hard_questions.pdf        # 2-page English hard defense Q&A (all sections)
│   ├── bonus.md                  # bonus features: verified assistant Q&A and what-if scenarios
│   ├── demo.mp4                  # 3.5-minute narrated app demo
│   ├── demo_bonus.mp4            # bonus demo: AI assistant and what-if simulator
│   └── demo_script.md            # timed walkthrough for the recorded demo
├── scripts/
│   ├── run_pipeline.py           # trains and evaluates everything end to end
│   ├── smoke_test_app.py         # headless test of the Streamlit app
│   ├── verify_bonus.py           # 18 checks for the assistant and what-if simulator
│   ├── build_report.py           # regenerates reports/report.pdf from the figures
│   └── build_slides.py           # updates the deck with the live URL and bonus slides
├── src/                          # data, features, recommenders, evaluation, segments, eda,
│                                 # assistant, whatif
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.11+ (we used 3.13.5 via Anaconda).

```bash
git clone https://github.com/Yousif-jox/MovieLens-Recommender-AIE323.git
cd MovieLens-Recommender-AIE323
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

Download the data from https://grouplens.org/datasets/movielens/latest/ and unzip it
so that `data/raw/ml-latest-small/ratings.csv` exists. The `ml-latest-small.zip` is
git-ignored; the four CSVs are small enough to commit if you prefer.

## Reproduce

Train and evaluate everything (EDA figures, split, segmentation, tuning, final models,
bundle):

```bash
python scripts/run_pipeline.py
```

This writes `data/processed/train.csv` and `test.csv`, all figures to
`reports/figures/`, metrics to `models/`, and the app bundle to `models/bundle.joblib`.
It takes a few minutes on a laptop CPU.

Run the notebooks in order for the written analysis:

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_understanding_eda.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_preprocessing_segmentation.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/03_recommenders_evaluation.ipynb
```

The notebooks call into `src/` instead of re-implementing logic, so the code and the
notebooks cannot drift apart.

Verify the bonus features (assistant answers and what-if scenarios) against the
stored results:

```bash
python scripts/verify_bonus.py
```

Regenerate the PDF report and refresh the slide deck (live URL, bonus slides).
These two generator scripts additionally need `reportlab`, `pillow` and
`python-pptx`; the deployed app itself only needs `requirements.txt`:

```bash
python scripts/build_report.py
python scripts/build_slides.py
```

## Run the app locally

```bash
streamlit run app/streamlit_app.py
```

The app opens with five tabs:

1. **Get recommendations** — pick an existing user or simulate a new user (cold start),
   choose an algorithm (Hybrid default, item-based, user-based, SVD, genre content),
   set the list length, and get titles, genres, predicted rating, match score and a short
   "why" explanation for item-based results. Results can be downloaded as CSV.
2. **Audience segments** — the three mined segments, their sizes, activity and genre
   profiles, plus the KMeans k-selection evidence.
3. **Data insights** — dataset metrics, the model comparison table, and key figures.
4. **AI assistant** — ask natural-language questions about the dataset, the models, a
   segment, a movie or a user. Answers are computed from the shipped bundle and metrics
   and show an `Evidence:` caption; unknown questions are refused instead of invented.
   Example buttons cover the questions verified in `reports/bonus.md`.
5. **What-if** — select a user, move the popularity weight (λ), the content strength and
   six genre sliders, or apply a preset (Action over romance, Ignore popularity,
   Sci-Fi night). The baseline and modified top-10 are shown side by side with
   picks changed, mean popularity, held-out NDCG@10, a rank-movement figure, the genre
   mix and an auto-written interpretation. Model predictions do not establish causation.

Headless check (used before submission):

```bash
python scripts/smoke_test_app.py
python scripts/verify_bonus.py
```

## Deploy on Streamlit Community Cloud

The app needs the trained bundle, so the whole repo (including `models/bundle.joblib`,
about 4 MB) must be on GitHub.

1. Push this folder to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. **New app** → pick the repository → branch `main` → main file `app/streamlit_app.py`.
4. Deploy. No secrets or API keys are needed.
5. Copy the public URL here and into `reports/report.pdf`.

The bundle is loaded once per session with `st.cache_resource`, so the first open takes
a few seconds and later interactions are instant.

## Limitations

- Small dataset: 610 users, so per-user evaluation is noisy and popularity dominates.
- Temporal split removes the ability to use future ratings; users whose last ratings are
  old contribute to metrics anyway.
- Explicit ratings only — no implicit plays, no rewatch signal.
- Genre features are coarse (19 labels, one-hot); no cast, director, plot or embedding
  features.
- The catalog is restricted to movies with ≥ 5 training ratings (3,038 titles), so
  metrics ignore the long tail.
- No item cold-start path beyond genres: a brand-new movie with no ratings can only be
  scored by the content model; CF and SVD need rating history.

## Future improvements

1. **Add implicit signals** (tags, watch history) — test `hit@10` against the current
   0.373 to see whether engagement data helps the cold majority.
2. **Learn embeddings for items** (e.g. LightGCN or sentence embeddings of plot text) —
   test NDCG@10; target is to beat the hybrid's 0.0804 with coverage above 10%.
3. **Per-user hybrid weighting** instead of one global λ — target NDCG ≥ 0.09 and a
   smaller gap between cold and warm users.
4. **Diversity-aware re-ranking** (MMR) — measure ILD and long-tail coverage while
   watching NDCG.

## Team

- Yousif Emad
- Ahmed Walid
- Judy Mohamed
- Youssef Nabil
- Youssef Ahmed
- Mohamed Salama

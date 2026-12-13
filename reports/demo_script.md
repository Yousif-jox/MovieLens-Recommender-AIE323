# Demo script (3-5 minutes)

Record the screen with the app already open at the deployment URL (or `streamlit run app/streamlit_app.py`).
The script is timed for about 4 minutes; the bracketed lines are what to click or point at.

## 0:00 - 0:25  Opening

"This is our AIE323 Project 5: a movie recommender and audience miner built on 100,836
MovieLens ratings from 610 users. The app you see runs the trained models live - every list
is scored when you ask for it, nothing is pre-computed."

[Show the title and the three tabs: Get recommendations, Audience segments, Data insights.]

## 0:25 - 1:05  Recommendations for an existing user

[Stay on **Get recommendations**. Keep **Existing MovieLens user** and **User 1**.
The default algorithm is **Hybrid (recommended)**, list length 10.]

"The left panel shows the user's history - mostly Star Wars, Gladiator, American Beauty -
and their mined segment: Action & Adventure Fans. The hybrid blends SVD scores with
popularity; on our temporal test split it has the best NDCG, 0.080, and a 37% hit rate."

[Point at the table: title, year, genres, predicted rating, match score, CSV button.]

"Predicted rating is the SVD estimate; match score is normalised inside this list so the
best pick is 100. The list can be downloaded as CSV."

## 1:05 - 1:35  Switching algorithms

[Click **Item-based CF**. Wait for the rerun. Point at the Why column.]

"Item-based CF asks which movies were rated similarly by the same people. It ranks worse
overall, NDCG 0.029, but it covers 52% of the catalogue instead of 3.5% - and it can
explain each pick from the user's own highly rated movies."

[Optional: click **Genre content** and mention the diverse lists, ILD 0.16 vs 0.78.]

## 1:35 - 2:15  Cold start

[Click **New user (cold start)**. Pick three movies in the multiselect, e.g. Toy Story,
Fight Club, Pulp Fiction. Set two sliders to 5 and one to 2.]

"A new user has no history, so the hybrid has nothing to personalise. The app switches to
the content model: a rating-weighted genre profile, blended with a small popularity prior.
This mirrors our cold-start result - NDCG 0.041 for users with fewer than 20 ratings versus
0.133 for users with more than 100."

[Point at the resulting list and the Why column.]

## 2:15 - 2:50  Audience segments

[Open the **Audience segments** tab.]

"KMeans on L2-normalised genre shares finds three stable groups, silhouette 0.328, which
beat Ward hierarchical clustering at 0.226. Action & Adventure fans, Drama & Crime fans,
and a Comedy & Romance group that rates the most movies, 161 per user, but gives the lowest
average score, 3.54. That last group is why we warn against equating activity with
satisfaction."

## 2:50 - 3:20  Data insights and method

[Open the **Data insights** tab. Point at the model table and the two charts.]

"All seven models were tuned on a temporal validation slice inside the training data and
evaluated on each user's last 20% of ratings, with already-rated movies masked. The honest
finding: popularity is a strong baseline, and the tuned SVD + popularity blend beats every
single model on ranking, but concentrates on a narrow catalogue slice."

## 3:20 - 3:50  Limits and next steps

"Limitations: only 610 users, explicit ratings only, coarse genre features, and the deep
long tail is excluded. Our top next steps are implicit and tag signals, learned item
embeddings, a per-user blend weight, and an MMR re-ranker - each with a measurable target
in the report."

## 3:50 - 4:00  Close

"Code, notebooks, figures and the model bundle are in the GitHub repository, and the README
has the exact commands to rebuild everything from the raw CSVs."

## Before recording

- Confirm the deployment URL loads and the first list appears (the bundle loads on first open).
- Close other browser tabs and notifications.
- Keep the pointer still while speaking; move it only when the script says to click.
- If Streamlit reruns slowly, wait in silence instead of clicking twice.

"""Build reports/report.pdf: AIE323 Project 5 report with the live app URL and bonus sections."""

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "report.pdf"

LIVE_URL = "https://movielens-recommender-aie323-kzngcjg4u2hngyotvxshzh.streamlit.app/"
REPO = "Yousif-jox/MovieLens-Recommender-AIE323"

NAVY = HexColor("#1F3B5C")
GRID = HexColor("#B9C4D0")
ALT = HexColor("#EEF2F7")
MUTED = HexColor("#555555")
CAPGRAY = HexColor("#444444")
COVER_GRAY = HexColor("#333333")
FOOT_GRAY = HexColor("#777777")
FOOT_LINE = HexColor("#CCCCCC")

PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 57
MARGIN_T = 51.4
MARGIN_B = 48
FRAME_W = PAGE_W - MARGIN_L - MARGIN_R

COVER_NAMES = [
    ["Yousif Emad", "Ahmed Walid", "Judy Mohamed"],
    ["Youssef Nabil", "Youssef Ahmed", "Mohamed Salama"],
]

# ---------------------------------------------------------------------------
# styles
# ---------------------------------------------------------------------------

body = ParagraphStyle(
    "body", fontName="Helvetica", fontSize=9.5, leading=14,
    alignment=TA_JUSTIFY, spaceAfter=6,
)
h1 = ParagraphStyle(
    "h1", fontName="Helvetica-Bold", fontSize=15, leading=18,
    textColor=NAVY, spaceBefore=0, spaceAfter=9, keepWithNext=1,
)
h2 = ParagraphStyle(
    "h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14,
    textColor=NAVY, spaceBefore=0, spaceAfter=7, keepWithNext=1,
)
h1_next_table = ParagraphStyle("h1nt", parent=h1, keepWithNext=0)
h2_next_table = ParagraphStyle("h2nt", parent=h2, keepWithNext=0)
cap_fig = ParagraphStyle(
    "capfig", fontName="Helvetica", fontSize=8, leading=10.5,
    textColor=CAPGRAY, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8,
)
cap_tbl = ParagraphStyle(
    "captbl", fontName="Helvetica", fontSize=8, leading=11,
    textColor=MUTED, alignment=TA_LEFT, spaceBefore=10, spaceAfter=6,
)
bullet = ParagraphStyle(
    "bullet", parent=body, leftIndent=12, bulletIndent=2, bulletFontSize=10,
)
numbered = ParagraphStyle("numbered", parent=body, leftIndent=12)
formula = ParagraphStyle(
    "formula", fontName="Helvetica", fontSize=9.5, leading=14,
    alignment=TA_CENTER, spaceBefore=0, spaceAfter=3,
)
refs = ParagraphStyle(
    "refs", fontName="Helvetica", fontSize=8, leading=17, textColor=MUTED,
)

cover_title = ParagraphStyle(
    "ctitle", fontName="Helvetica-Bold", fontSize=24, leading=30,
    alignment=TA_CENTER, textColor=NAVY,
)
cover_sub = ParagraphStyle(
    "csub", fontName="Helvetica", fontSize=11.5, leading=16,
    alignment=TA_CENTER, textColor=COVER_GRAY,
)
cover_names = ParagraphStyle(
    "cnames", fontName="Helvetica", fontSize=10.5, leading=20,
    alignment=TA_CENTER,
)
cover_uni = ParagraphStyle(
    "cuni", fontName="Helvetica", fontSize=11.5, leading=22,
    alignment=TA_CENTER, textColor=COVER_GRAY,
)
cover_url = ParagraphStyle(
    "curl", fontName="Helvetica-Bold", fontSize=10.5, leading=15,
    alignment=TA_CENTER, textColor=NAVY,
)
cover_summary = ParagraphStyle(
    "csum", fontName="Helvetica", fontSize=9.5, leading=14, alignment=TA_LEFT,
)

# cell styles
pdesc_name = ParagraphStyle(
    "pdescname", fontName="Helvetica-Bold", fontSize=9.5, leading=14, alignment=TA_LEFT,
)
pdesc_text = ParagraphStyle(
    "pdesctext", fontName="Helvetica", fontSize=9.5, leading=14, alignment=TA_JUSTIFY,
)
p95 = ParagraphStyle("p95", fontName="Helvetica", fontSize=9.5, leading=14, alignment=TA_LEFT)
p82 = ParagraphStyle("p82", fontName="Helvetica", fontSize=8.2, leading=11.2, alignment=TA_LEFT)
p82c = ParagraphStyle("p82c", parent=p82, alignment=TA_CENTER)
p82h = ParagraphStyle("p82h", parent=p82, fontName="Helvetica-Bold", textColor=colors.white)
p82hc = ParagraphStyle("p82hc", parent=p82h, alignment=TA_CENTER)


def link(url):
    return f'<link href="{url}"><font color="#1F3B5C">{url}</font></link>'


# ---------------------------------------------------------------------------
# flowable helpers
# ---------------------------------------------------------------------------

def fig(name, width, caption):
    path = FIG / name
    with PILImage.open(path) as im:
        ratio = im.size[1] / im.size[0]
    img = Image(str(path), width=width, height=width * ratio)
    img.hAlign = "CENTER"
    return KeepTogether([img, Paragraph(caption, cap_fig)])


def plain_table(rows, col_widths, aligns, font_size=8.2, leading=11.2):
    n_rows = len(rows)
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), leading),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]
    for r in range(2, n_rows, 2):
        style.append(("BACKGROUND", (0, r), (-1, r), ALT))
    for c, a in enumerate(aligns):
        style.append(("ALIGN", (c, 0), (c, -1), a))
    t = Table(rows, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(TableStyle(style))
    return t


def table_block(table, caption):
    return KeepTogether([table, Paragraph(caption, cap_tbl)])


def para_cell(text, style):
    return Paragraph(text, style)


# ---------------------------------------------------------------------------
# story
# ---------------------------------------------------------------------------

story = []

# ---- cover ----------------------------------------------------------------
story.append(Spacer(1, 90.7))
story.append(Paragraph("MovieLens Recommender &amp; Audience Mining", cover_title))
story.append(Spacer(1, 6.0))
story.append(Paragraph("AIE323 Data Mining - Guided Project 5", cover_sub))
story.append(Spacer(1, 20.9))
story.append(Paragraph(
    "A recommender built from 100,836 ratings, seven models compared, audience segmentation, "
    "a deployed Streamlit app, and two bonus extensions",
    cover_sub,
))
story.append(Spacer(1, 72.3))
names = Table(
    [[Paragraph(n, cover_names) for n in row] for row in COVER_NAMES],
    colWidths=[FRAME_W / 3] * 3,
    hAlign="CENTER",
)
names.setStyle(TableStyle([
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ("TOPPADDING", (0, 0), (-1, -1), 0),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
]))
story.append(names)
story.append(Spacer(1, 15.2))
story.append(Paragraph(
    "Alamein International University - Faculty of Computer Science and Engineering<br/>December 2026",
    cover_uni,
))
story.append(Spacer(1, 16))
story.append(Paragraph("Live app: " + link(LIVE_URL), cover_url))
story.append(Spacer(1, 34))
summary = Table(
    [[Paragraph(
        "<b>Summary.</b> We predict which movies a user will rate highly and explain the audience "
        "behind the ratings. The final model is a hybrid of SVD matrix factorization and popularity "
        "(NDCG@10 = 0.0804, hit rate 37.3%), tuned on a temporal validation split and evaluated on "
        "each user's last 20% of ratings. KMeans on genre-share profiles finds three stable audience "
        "segments (silhouette 0.328). The deployed Streamlit app adds two bonus extensions: an "
        "evidence-based data-mining assistant that answers questions from the project artefacts and "
        "refuses when evidence is missing, and a what-if simulator that re-ranks the same model under "
        "changed popularity weights and genre emphasis. Results, figures, notebooks and the app are "
        "fully reproducible from the repo.",
        cover_summary,
    )]],
    colWidths=[447.9],
    hAlign="CENTER",
)
summary.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, -1), ALT),
    ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
    ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ("TOPPADDING", (0, 0), (-1, -1), 8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
]))
story.append(summary)
story.append(PageBreak())

# ---- 1. Problem and dataset ----------------------------------------------
story.append(Paragraph("1. Problem and dataset", h1))
story.append(Paragraph(
    "A streaming catalogue has thousands of titles and each viewer only ever sees a few. The task is "
    "to rank unseen movies for a user so that the titles they would actually enjoy come first, and to "
    "describe the audience well enough that the catalogue team can plan around it. We use the "
    "MovieLens <i>ml-latest-small</i> release (GroupLens Research): explicit ratings from 0.5 to 5 "
    "stars, collected between March 1996 and September 2018. It is small, clean and well documented, "
    "which lets us compare many models fairly and still finish the whole pipeline on a laptop.",
    body,
))
story.append(Paragraph(
    "There is no single global class label. The prediction targets are the rating value itself (a "
    "regression target, evaluated with RMSE and MAE) and whether a held-out rating is relevant, "
    "defined as rating &gt;= 3.5 (a ranking target, evaluated with precision, recall, NDCG and hit "
    "rate). Treating both targets explicitly is what makes the evaluation match how the app is used.",
    body,
))
t1 = plain_table(
    [
        ["Property", "Value", "Property", "Value"],
        ["Ratings", "100,836", "Users", "610"],
        ["Movies rated", "9,724", "Genres", "19"],
        ["Mean rating", "3.50", "Ratings >= 4", "48.2%"],
        ["Median ratings / user", "70.5", "Matrix sparsity", "98.3%"],
        ["Train / test ratings", "80,672 / 20,164", "Modelled catalogue", "3,038 movies"],
    ],
    [113.4, 110.5, 113.4, 110.6],
    ["LEFT", "CENTER", "LEFT", "CENTER"],
)
story.append(table_block(t1, (
    "Table 1. Dataset at a glance. The modelled catalogue keeps movies with at least five training "
    "ratings so that item statistics are not estimated from noise."
)))

# ---- 2. Exploratory analysis ---------------------------------------------
story.append(Paragraph("2. Exploratory analysis", h1))
story.append(Paragraph(
    "We produced fourteen EDA figures; each one is interpreted in notebook 01. The main findings are "
    "summarised below with the four figures that shaped later design decisions.",
    body,
))
story.append(fig("01_rating_distribution.png", 255.1, (
    "Figure 1. Ratings are skewed toward the positive side: mean 3.50, 48.2% of ratings are 4 or 5, "
    "and 1-star ratings are rare. A model that always predicts the mean is already hard to beat on RMSE."
)))
story.append(Paragraph(
    "The rating distribution sets a high baseline: users mostly rate what they chose to watch, so the "
    "average is positive and half-stars are used. This is why we report both rating error (RMSE/MAE) "
    "and ranking quality (NDCG, hit rate) - a model can look accurate while recommending the same safe "
    "titles to everyone.",
    body,
))
story.append(fig("04_long_tail.png", 255.1, (
    "Figure 2. The long tail: the top 1% of movies receive 15.7% of all ratings, and the median movie "
    "has only a handful of ratings. Popularity is a strong signal, but raw averages on rare movies are "
    "unreliable."
)))
story.append(Paragraph(
    "The long tail justifies two design choices. First, popularity is included as its own baseline and "
    "as a blend component rather than being treated as a nuisance. Second, movie quality is estimated "
    "with Bayesian smoothing (figure 14 in notebook 01), which pulls rare movies toward the global mean "
    "instead of letting a single 5-star rating create a fake classic.",
    body,
))
story.append(fig("07_genre_counts.png", 255.1, (
    "Figure 3. Drama (4,178 titles) and Comedy (3,756) dominate the catalogue; Film-Noir, Documentary "
    "and Western are rare. Genre shares are therefore informative about taste but imbalanced across items."
)))
story.append(Paragraph(
    "Genres are the only content signal available in this release, so they carry the cold-start and "
    "segmentation analysis. Because Drama and Comedy dominate, we compare users on <i>shares</i> of "
    "their ratings per genre rather than raw counts, otherwise every active user would look like a "
    "Drama fan.",
    body,
))
story.append(fig("09_ratings_over_time.png", 255.1, (
    "Figure 4. Rating activity is uneven over time, with a peak in 2016-2018. The per-user temporal "
    "split respects this: the model is trained on a user's earlier ratings and tested on their later ones."
)))

# ---- 3. Preprocessing and leakage control --------------------------------
story.append(Paragraph("3. Preprocessing and leakage control", h1))
story.append(Paragraph(
    "The raw files are already tidy, but we still run an explicit cleaning step so the notebook is "
    "honest about what was checked: duplicate (user, movie, timestamp) rows are removed, ratings "
    "outside 0.5-5 are dropped (none found), timestamps are parsed, and genres are split into lists "
    "with the release year extracted from the title. Missing ratings do not exist; missing release "
    "years are kept as NaN and imputed with the median only where a numeric year is needed. Movie "
    "titles are used for display only and never as features.",
    body,
))
story.append(Paragraph(
    "Outliers are handled by design rather than deletion. The rating scale is bounded and ordinal, so "
    "there are no extreme rating values; the unusual behaviour is the long tail of very active users "
    "and rarely rated movies. We keep those rows, apply log1p to rating counts, use Bayesian smoothing "
    "for movie averages and restrict collaborative filtering to movies with at least five training "
    "ratings. This preserves real behaviour while preventing thin evidence from dominating similarity "
    "estimates.",
    body,
))
story.append(Paragraph(
    "Encoding and scaling: user and movie ids are mapped to contiguous matrix indices; genres are "
    "encoded as a 19-column multi-label binary matrix (multi-label binariser); genre-share user vectors "
    "are L2-normalised for cosine clustering; the hybrid blends per-user z-scores of SVD and "
    "popularity; and the behaviour-feature comparison uses StandardScaler. Counts are log-transformed "
    "before scaling. No model sees raw identifiers or unscaled counts.",
    body,
))
story.append(Paragraph(
    "The evaluation protocol is the part that matters most. For every user we sort ratings by "
    "timestamp and hold out the last 20% as the test set (80,672 train / 20,164 test). Hyperparameters "
    "are tuned on a further temporal validation slice inside the training data (the last 10% of each "
    "user's training ratings), never on test. The modelling catalogue, popularity counts, Bayesian "
    "averages, user profiles and item similarities are all computed from training data only. During "
    "ranking evaluation, movies the user already rated in training are masked out, and a user only "
    "enters the metric if at least one test movie is in the modelled catalogue (595 of 610 users "
    "qualify). This prevents the classic mistake of measuring a recommender on items it has already "
    "seen the answer for.",
    body,
))

# ---- 4. Feature engineering and audience segmentation --------------------
story.append(Paragraph("4. Feature engineering and audience segmentation", h1))
story.append(Paragraph(
    "For modelling we build a sparse user-item matrix over the 3,038-item catalogue. User features "
    "include activity (number of ratings, log count), generosity (mean and standard deviation of "
    "ratings, share of ratings &gt;= 4 and &lt;= 2), tenure and recency, average release year, and a "
    "share vector over the 19 genres. Movie features include rating count, mean rating and a "
    "Bayes-smoothed average. These features feed the content baseline, the cold-start recommender and "
    "the segmentation.",
    body,
))
story.append(Paragraph(
    "For segmentation we cluster users in <i>taste space</i>: each user is represented by the share of "
    "their ratings in each genre, L2-normalised, and compared with cosine distance. We compared three "
    "representations before choosing: behaviour-only features, the genre-share profile, and a weighted "
    "combination. Behaviour-only and the full feature set produced weak structure (silhouette around "
    "0.10-0.22), while the genre-share space separates cleanly (0.328). PCA on the taste vectors keeps "
    "57% of the variance in two components and preserves the same groups, so dimensionality is not the "
    "bottleneck; PCA is used for display and the 19 genre columns are kept for clustering.",
    body,
))
story.append(Paragraph(
    "k is chosen by sweeping 2-8 and keeping the largest k whose silhouette is within 0.01 of the best "
    "and whose smallest cluster holds at least 5% of users; this selects k = 3. Ward hierarchical "
    "clustering on the same space reaches silhouette 0.226 and is kept as a comparison, not as the "
    "final model.",
    body,
))
t2 = plain_table(
    [
        ["Segment", "Users", "Share", "Avg ratings", "Avg rating", "Most rated genres"],
        ["Action & Adventure Fans", "234", "38.4%", "116", "3.71", "Action, Adventure, Sci-Fi"],
        ["Drama & Crime Fans", "232", "38.0%", "131", "3.68", "Drama, Crime, Thriller"],
        ["Critical Comedy & Romance Fans", "144", "23.6%", "161", "3.54", "Comedy, Romance, Children"],
    ],
    [153.0, 45.4, 42.5, 62.4, 62.3, 138.9],
    ["LEFT", "CENTER", "CENTER", "CENTER", "CENTER", "CENTER"],
)
story.append(table_block(t2, (
    "Table 2. Audience segments (KMeans, k=3, silhouette 0.328). The names are generated from each "
    "cluster's genre deviations; they describe the group, not individual users."
)))

story.append(fig("16_segments_pca.png", 297.6, (
    "Figure 5. Segments in the first two PCA components of genre-share space (57% of variance "
    "explained). The groups are separated but not perfectly balanced - real audiences overlap."
)))
story.append(fig("17_segment_genres.png", 354.3, (
    "Figure 6. Genre profile per segment. Action/Adventure, Drama/Crime and Comedy/Romance form the "
    "three clear axes; the third group rates the most movies (161 on average) yet gives the lowest "
    "scores (3.54)."
)))

# ---- 5. Recommendation models --------------------------------------------
story.append(Paragraph("5. Recommendation models", h1))
story.append(Paragraph(
    "Seven models were implemented in <i>src/recommenders.py</i>, all sharing one interface (score a "
    "user, exclude already-rated items, return top-k). The choices are deliberate: two baselines are "
    "included because the EDA showed that popularity and the global mean are strong on this dataset; "
    "user-based and item-based CF satisfy the project's neighbourhood requirements and test whether "
    "local similarity adds value; SVD adds latent structure and the best rating accuracy; the genre "
    "content model is the only approach that can score new items and cold users; and the hybrid "
    "combines the two strongest signals.",
    body,
))
model_rows = [
    ("Popularity baseline",
     "Ranks movies by log(1 + number of training ratings). Represents the catalogue-wide audience "
     "preference and is the fallback for unknown users."),
    ("Bias baseline",
     "Regularised global mean + user bias + item bias, fitted with iterative updates. Predicts "
     "ratings; ranking comes from predicted values."),
    ("User-based CF",
     "Adjusted cosine between users on mean-centred ratings, top-10 neighbours, weighted average of "
     "neighbour ratings. Tuned k=10."),
    ("Item-based CF",
     "Adjusted cosine between item columns, top-10 similar items per movie, weighted sum of the "
     "user's ratings. Also produces a 'why' explanation."),
    ("SVD matrix factorization",
     "Truncated SVD (50 factors) on the user-item residual matrix after bias removal; reconstructs "
     "scores for unseen items."),
    ("Hybrid SVD + Popularity",
     "Per-user z-scores of SVD and popularity scores, blended with weight lambda=3.0 toward "
     "popularity. The selected final model."),
    ("Genre content baseline",
     "User profile = rating-weighted average of genre vectors (rating - 3 as weight), cosine "
     "similarity to each movie's genre vector. Supports cold start."),
]
mt = Table(
    [[Paragraph(n, pdesc_name), Paragraph(d, pdesc_text)] for n, d in model_rows],
    colWidths=[121.9, 326.0],
    hAlign="CENTER",
)
mt_style = [
    ("GRID", (0, 0), (-1, -1), 0.4, GRID),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
]
for r in range(1, len(model_rows), 2):
    mt_style.append(("BACKGROUND", (0, r), (-1, r), ALT))
mt.setStyle(TableStyle(mt_style))
story.append(mt)

t3 = plain_table(
    [
        ["Model", "RMSE", "MAE", "NDCG@10", "P@10", "R@10", "Hit@10", "Coverage", "Novelty", "ILD"],
        ["Popularity baseline", "-", "-", "0.0736", "0.0651", "0.0523", "0.3492", "3.2%", "8.45", "0.793"],
        ["Bias baseline", "0.9535", "0.7260", "0.0282", "0.0242", "0.0183", "0.1898", "2.7%", "10.59", "0.829"],
        ["User-based CF", "0.9795", "0.7499", "0.0179", "0.0186", "0.0197", "0.1644", "44.6%", "11.14", "0.792"],
        ["Item-based CF", "0.9964", "0.7477", "0.0292", "0.0302", "0.0326", "0.2339", "52.1%", "10.96", "0.811"],
        ["SVD (50 factors)", "0.9124", "0.7010", "0.0459", "0.0400", "0.0243", "0.2525", "6.5%", "10.26", "0.819"],
        ["Hybrid SVD + Pop (lambda=3)", "0.9124", "0.7010", "0.0804", "0.0714", "0.0566", "0.3729", "3.5%", "8.50", "0.783"],
        ["Genre content baseline", "-", "-", "0.0157", "0.0156", "0.0118", "0.1288", "51.4%", "12.14", "0.165"],
    ],
    [124.7, 42.5, 42.6, 48.2, 42.5, 42.5, 42.5, 48.2, 42.5, 36.9],
    ["LEFT"] + ["CENTER"] * 9,
    font_size=7.4,
    leading=10.4,
)
story.append(table_block(t3, (
    "Table 3. Test-set results after tuning. RMSE/MAE are rating metrics (only models that predict "
    "ratings); NDCG, precision, recall, hit rate, coverage, novelty and intra-list diversity (ILD) are "
    "top-10 ranking metrics over the full catalogue."
)))
story.append(fig("19_model_comparison.png", 425.2, (
    "Figure 7. Ranking quality versus catalogue coverage. The hybrid wins on NDCG and hit rate; "
    "item-based CF and the content model cover over 50% of the catalogue but rank much worse. There is "
    "no free lunch."
)))
story.append(Paragraph(
    "Three results stood out. (1) The popularity baseline is a genuinely strong ranker on this dataset "
    "- NDCG 0.0736 beats every single personalized model, because with 610 users the test set rewards "
    "crowd favourites. (2) SVD is the most accurate rating model (RMSE 0.9124, MAE 0.7010) but its "
    "pure ranking is weak (NDCG 0.0459), so we blend its scores with popularity. (3) The tuned blend "
    "(lambda=3.0) reaches the best NDCG (0.0804), hit rate (37.3%) and recall (5.7%) at the cost of "
    "coverage (3.5%). If the business wants catalogue discovery instead of click-through, item-based "
    "CF (coverage 52.1%) or the content model (coverage 51.4%) are the honest alternatives; the "
    "content model's lists are genre-narrow (ILD 0.16), so pair it with diversity-aware re-ranking.",
    body,
))
story.append(fig("20_hyperparameter_tuning.png", 425.2, (
    "Figure 8. Validation curves used for tuning: user-KNN k, item-KNN k, SVD factors and the hybrid "
    "weight. The selected values (k=10, k=10, 50 factors, lambda=3.0) are the peaks or plateaus of "
    "each curve."
)))

# ---- 6. Cold start and error analysis ------------------------------------
t4 = plain_table(
    [
        ["Training ratings", "Users", "NDCG@10", "P@10", "R@10"],
        ["<20", "66", "0.0411", "0.0379", "0.1038"],
        ["20-50", "203", "0.0432", "0.0399", "0.0664"],
        ["50-100", "117", "0.0758", "0.0615", "0.0551"],
        ["100+", "204", "0.1327", "0.1191", "0.0324"],
    ],
    [113.4, 85.0, 85.0, 85.1, 85.0],
    ["LEFT", "CENTER", "CENTER", "CENTER", "CENTER"],
)
story.append(KeepTogether([
    Paragraph("6. Cold start and error analysis", h1_next_table),
    table_block(t4, (
        "Table 4. Hybrid NDCG by user history size. Personalization quality roughly triples between the "
        "coldest and warmest users, which is why the app has a dedicated cold-start mode."
    )),
]))
story.append(fig("21_cold_start_ndcg.png", 311.8, (
    "Figure 9. NDCG by activity bin. Users with fewer than 20 training ratings get 0.041; users with "
    "100+ get 0.133. Genre picks at signup are the cheapest way to move a new user up this curve."
)))
story.append(Paragraph(
    "Item cold start is the mirror image. A movie with fewer than five training ratings sits outside "
    "the modelled catalogue, so CF and SVD cannot score it at all; the genre content model can score "
    "it immediately from its genre vector. This is why the content model remains in the bundle and in "
    "the app, and why coverage differs so much between models: the hybrid concentrates on items with "
    "strong evidence, while the content model can reach new or rare titles but ranks them less "
    "accurately. Diversity follows the same trade-off: intra-list diversity (1 - mean genre Jaccard, "
    "higher = more varied) is lower for the genre-focused content model (ILD 0.16) than for the "
    "hybrid (ILD 0.78), and item-based CF covers 52.1% of the catalogue at the cost of ranking "
    "quality.",
    body,
))
story.append(Paragraph(
    "Error analysis in notebook 03 also splits test ratings by movie popularity. The hybrid's error is "
    "lowest on popular movies and grows on the long tail, where training data is scarce - the same "
    "pattern the cold-start table shows at the user level. This is a data limitation, not an "
    "implementation bug.",
    body,
))

# ---- 7. Actionable insights ----------------------------------------------
story.append(Paragraph("7. Actionable insights", h1))
insights = [
    "<b>1. Always blend popularity into the default ranking.</b> Popularity alone reaches NDCG 0.0736, "
    "higher than every single personalized model; the SVD+popularity blend raises it to 0.0804 and hit "
    "rate to 37.3%. Ship the hybrid as the default and keep popularity as the fallback.",
    "<b>2. Treat the audience as three taste groups, not one.</b> KMeans on genre shares (silhouette "
    "0.328) gives Action/Adventure (38%), Drama/Crime (38%) and Comedy/Romance (24%). Use segment-level "
    "rows and posters for new users; the app already shows the user's segment.",
    "<b>3. Do not confuse activity with satisfaction.</b> The Comedy/Romance group rates the most movies "
    "(161 on average) but gives the lowest mean rating (3.54). Engagement metrics alone would overvalue "
    "this group; track rating level separately.",
    "<b>4. Ask new users for a few genre picks.</b> Cold users (&lt;20 ratings) get NDCG 0.041 versus "
    "0.133 for users with 100+. Ten onboarding ratings or genre choices move a user into a better bin; "
    "the app's cold-start mode simulates this input.",
    "<b>5. Choose the model by business goal, not one leaderboard.</b> The hybrid concentrates on 3.5% "
    "of the catalogue; item-based CF covers 52.1% at lower NDCG, and the content model covers 51.4% "
    "but with narrower genre lists (ILD 0.16 vs 0.78 for the hybrid). Discovery-driven surfaces "
    "should use the high-coverage models or an MMR re-ranker.",
    "<b>6. Smooth rare-movie averages before showing them.</b> The top 1% of movies hold 15.7% of "
    "ratings; most titles have a handful of ratings. Bayes-smoothed averages (figure 14) prevent a "
    "single 5-star rating from promoting an obscure title.",
]
for item in insights:
    story.append(Paragraph(item, numbered))

# ---- 8. Limitations and future improvements ------------------------------
story.append(Paragraph("8. Limitations and future improvements", h1))
story.append(Paragraph("Limitations:", h2))
for item in [
    "<b>Scale:</b> 610 users and about 100k ratings. Per-user metrics are noisy and crowd favourites "
    "dominate, so conclusions may not transfer to a production catalogue.",
    "<b>Explicit ratings only:</b> no plays, skips, completion or rewatch signals, which are what real "
    "recommenders use most.",
    "<b>Content features are coarse:</b> 19 genre labels, no cast, director, plot or learned embeddings.",
    "<b>The modelled catalogue excludes movies with fewer than five training ratings,</b> so the "
    "measured metrics say nothing about the deep long tail, and a new movie cannot be scored by CF or "
    "SVD until it accumulates ratings.",
    "<b>Offline metrics are proxies:</b> NDCG and hit rate cannot capture surprise, freshness or why a "
    "user watched something.",
]:
    story.append(Paragraph(item, bullet, bulletText="\u2022"))

chk = ParagraphStyle("chk", parent=p95, alignment=TA_CENTER)
t5_rows = [
    [Paragraph("#", p82h), Paragraph("Improvement", p82h), Paragraph("Why", p82h),
     Paragraph("How", p82h), Paragraph("Test metric", p82h), Paragraph("Priority", p82h)],
    ["1", Paragraph("Implicit and tag signals", p95), Paragraph("Ratings are sparse; behaviour is dense.", p95),
     Paragraph("Add tags.csv and synthetic play/skip events; train a hybrid implicit+explicit model.", p95),
     Paragraph("Hit@10 &gt; 0.373 at equal coverage", p95), Paragraph("High", p95)],
    ["2", Paragraph("Learned item embeddings", p95), Paragraph("Genres cannot separate similar plots.", p95),
     Paragraph("Sentence embeddings of plot summaries or LightGCN on the rating graph; feed the hybrid.", p95),
     Paragraph("NDCG@10 &gt; 0.0804 with coverage &gt; 10%", p95), Paragraph("High", p95)],
    ["3", Paragraph("Per-user blend weight", p95), Paragraph("One global lambda ignores user differences.", p95),
     Paragraph("Model lambda as a function of activity and segment; tune on validation only.", p95),
     Paragraph("NDCG@10 &gt;= 0.09; smaller cold/warm gap", p95), Paragraph("Medium", p95)],
    ["4", Paragraph("Diversity-aware re-ranking", p95), Paragraph("Hybrid lists are narrow and popularity-heavy.", p95),
     Paragraph("MMR or calibrated re-ranking over the top-100 candidates; monitor ILD and long-tail share.", p95),
     Paragraph("ILD &gt;= 0.5 with NDCG loss &lt; 0.005", p95), Paragraph("Medium", p95)],
    ["5", Paragraph("Online evaluation", p95), Paragraph("Offline metrics do not prove user value.", p95),
     Paragraph("A/B test the hybrid against popularity on click-through and watch time.", p95),
     Paragraph("CTR lift &gt;= 5% with no retention drop", p95), Paragraph("Low (needs traffic)", p95)],
]
t5 = Table(t5_rows, colWidths=[19.8, 96.4, 102.1, 130.4, 93.5, 53.9], hAlign="CENTER")
t5.setStyle(TableStyle([
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, 0), 8.2),
    ("LEADING", (0, 0), (-1, 0), 11.2),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ("BACKGROUND", (0, 2), (-1, 2), ALT),
    ("BACKGROUND", (0, 4), (-1, 4), ALT),
    ("GRID", (0, 0), (-1, -1), 0.4, GRID),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
]))
story.append(KeepTogether([
    Paragraph("Future improvements (why, how, success metric, priority):", h2_next_table),
    table_block(t5, (
        "Table 5. Improvement plan. Every item names the metric that would prove it worked and a priority "
        "based on expected impact versus effort."
    )),
]))

# ---- 9. Deployment ---------------------------------------------------------
story.append(Paragraph("9. Deployment", h1))
story.append(Paragraph(
    "The interactive app is built with Streamlit and runs the trained bundle directly - there is no "
    "mock or hard-coded answer anywhere; every list is scored by the selected model at request time. It "
    "is deployed on Streamlit Community Cloud from the public GitHub repository ("
    f"{REPO}, branch main) with entry point <i>app/streamlit_app.py</i>.",
    body,
))
story.append(Paragraph(
    f"<b>Public URL:</b> {link(LIVE_URL)}",
    body,
))
story.append(Paragraph("What the app does:", h2))
app_bullets = [
    "<b>Get recommendations:</b> existing user (dropdown with history and segment badge) or new user "
    "(cold start: pick up to 8 movies and rate them with sliders). Choose hybrid, item-based, "
    "user-based, SVD or genre content; set list length 5-20. Output: title, year, genres, predicted "
    "rating, match score 0-100 and a short reason. The list can be downloaded as CSV.",
    "<b>Audience segments:</b> segment sizes, activity and genre profiles, the k-selection evidence, "
    "and the current user's segment.",
    "<b>Data insights:</b> dataset metrics, the full model comparison table and key figures.",
    "<b>AI assistant (bonus):</b> natural-language questions are answered from the same bundle and "
    "metrics with evidence captions, and out-of-scope questions are refused (Section 10.1).",
    "<b>What-if analysis (bonus):</b> re-score the hybrid with another popularity weight or genre "
    "emphasis and compare the baseline and modified lists live, with held-out NDCG, rank movement and "
    "genre share (Section 10.2).",
    "<b>Input validation:</b> only catalogue movies can be selected, ratings are constrained to 0.5-5, "
    "the number of cold-start picks is capped, and already-rated movies are excluded from "
    "recommendations. Invalid or empty input produces a warning instead of a crash, and the app scores "
    "through the same bundle and preprocessing used in training.",
]
for item in app_bullets:
    story.append(Paragraph(item, bullet, bulletText="\u2022"))
story.append(Paragraph(
    "Reproducibility: <i>scripts/run_pipeline.py</i> rebuilds data splits, figures, metrics and the "
    "4 MB model bundle from the raw CSVs with a fixed random seed (42). <i>scripts/smoke_test_app.py</i> "
    "runs the app headlessly and checks that every algorithm returns ten rows and that the cold-start "
    "flow produces explanations. <i>scripts/verify_bonus.py</i> recomputes the bonus expectations from "
    "the saved artefacts and checks the assistant and what-if outputs (18/18 checks pass). "
    "<i>requirements.txt</i> pins versions with wheels for Python 3.14, the runtime used by Streamlit "
    "Community Cloud. The three notebooks are executed end-to-end and included with their outputs.",
    body,
))

# ---- 10. Bonus extensions --------------------------------------------------
story.append(Paragraph("10. Bonus extensions", h1))
story.append(Paragraph(
    "Two bonus extensions were added on top of the deployed project. Both use the same trained bundle, "
    "the same held-out temporal split and the same mined segments as the main app, so nothing is "
    "re-implemented or hard-coded; they are exposed as two extra tabs in the live app and checked "
    "automatically by <i>scripts/verify_bonus.py</i> (18/18 checks pass).",
    body,
))
story.append(Paragraph("10.1 Smart data-mining assistant", h2))
story.append(Paragraph(
    "The assistant (<i>src/assistant.py</i>) maps a question to an intent and then answers by computing "
    "the value from project artefacts - <i>models/bundle.joblib</i>, <i>models/metrics.json</i>, "
    "<i>models/model_comparison.csv</i>, <i>models/tuning.csv</i> and <i>data/processed/test.csv</i> - "
    "never from an external model or memory. Each answer carries a table when useful and an "
    "<i>Evidence:</i> caption naming its source. If the question cannot be grounded in the project, "
    "the assistant refuses instead of guessing.",
    body,
))
story.append(Paragraph(
    "Ten representative questions were asked in the deployed app and verified against values "
    "recomputed from the artefacts (Table 6); Figures 10 and 11 show two of them. Recommendations and "
    "explanations match the main app's model call exactly.",
    body,
))

qa_rows = [
    [Paragraph("#", p82hc), Paragraph("Question asked in the app", p82h),
     Paragraph("Verified answer (source)", p82h), Paragraph("Match", p82hc)],
    ["1", Paragraph("How many ratings are in the dataset?", p82),
     Paragraph("100,836 ratings, 610 users, 9,724 movies, 19 genres, 98.3% sparse, 1996-03-29 to "
               "2018-09-24 (metrics.json: eda, split)", p82), Paragraph("Yes", p82c)],
    ["2", Paragraph("Which model has the best NDCG@10?", p82),
     Paragraph("Hybrid SVD + Popularity, NDCG@10 = 0.0804, plus the full comparison table "
               "(model_comparison.csv)", p82), Paragraph("Yes", p82c)],
    ["3", Paragraph("Recommend 5 movies for user 1", p82),
     Paragraph("Identical IDs and order to the model call used by the main app: live "
               "hybrid.recommend(1, 5) + svd.predict", p82), Paragraph("Yes", p82c)],
    ["4", Paragraph("Why is Shawshank Redemption recommended for user 1?", p82),
     Paragraph("SVD 5.00/5, rank #1 of 3,038 unseen movies, item anchors with similarities "
               "(svd.predict, hybrid.score_user, itemknn.explain)", p82), Paragraph("Yes", p82c)],
    ["5", Paragraph("What segment is user 1 in?", p82),
     Paragraph("Action &amp; Adventure Fans, same as the segments tab (bundle clusters, "
               "cluster_names)", p82), Paragraph("Yes", p82c)],
    ["6", Paragraph("How many movies are modelled?", p82),
     Paragraph("3,038 of 9,724 movies (at least 5 training ratings) (metrics.json: catalogue)", p82),
     Paragraph("Yes", p82c)],
    ["7", Paragraph("How does cold start perform?", p82),
     Paragraph("NDCG@10 0.041 (under 20 ratings) to 0.133 (100+), four bins "
               "(metrics.json: cold_start)", p82), Paragraph("Yes", p82c)],
    ["8", Paragraph("What does coverage mean?", p82),
     Paragraph("Metric glossary definition plus the best model: Item-based CF, 52.1% "
               "(model_comparison.csv)", p82), Paragraph("Yes", p82c)],
    ["9", Paragraph("How was the hybrid tuned?", p82),
     Paragraph("k=10 / k=10 / 50 factors / lambda=3.0; lambda sweep from 0.0212 to 0.0384 with "
               "coverage 5.8% to 3.0% (metrics.json: tuned, tuning.csv)", p82), Paragraph("Yes", p82c)],
    ["10", Paragraph("Who directed Inception?", p82),
     Paragraph("No project evidence: refuses - \"I could not find evidence ... so I will not guess.\"", p82),
     Paragraph("Yes", p82c)],
]
t6 = Table(qa_rows, colWidths=[20.0, 112.0, 332.5, 40.0], hAlign="CENTER", repeatRows=1)
t6_style = [
    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ("GRID", (0, 0), (-1, -1), 0.4, GRID),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
]
for r in range(2, len(qa_rows), 2):
    t6_style.append(("BACKGROUND", (0, r), (-1, r), ALT))
t6.setStyle(TableStyle(t6_style))
story.append(table_block(t6, (
    "Table 6. Verified assistant questions (deployed app). Every answer is recomputed from the project "
    "artefacts by scripts/verify_bonus.py; out-of-scope questions are refused."
)))
story.append(fig("22_bonus_assistant.png", 425.2, (
    "Figure 10. Deployed AI assistant tab: 'Which model has the best NDCG@10?' is answered from "
    "model_comparison.csv with the full comparison table and an evidence caption."
)))
story.append(fig("23_bonus_assistant_refusal.png", 470.0, (
    "Figure 11. Out-of-scope question: when no project evidence exists ('Who directed Inception?'), the "
    "assistant refuses instead of guessing."
)))
story.append(Paragraph(
    "Guardrails: answers are computed from the bundle at request time, so they cannot drift from the "
    "main app's recommendations; metric questions first check a glossary and otherwise fall through to "
    "the other evidence handlers; movie titles are matched on normalised phrases (case, punctuation, "
    "\"X, The\" ordering, optional leading article) with a fuzzy fallback, and ambiguous or unknown "
    "titles return \"no evidence\" rather than a wrong movie. The deployed app was also checked "
    "end-to-end with an automated browser run over all four tabs (9/9 checks, including the assistant "
    "and the what-if tab).",
    body,
))

story.append(Paragraph("10.2 What-if analysis", h2))
story.append(Paragraph(
    "The what-if simulator (<i>src/whatif.py</i>) lets the user change the hybrid scoring inputs and "
    "re-rank the catalogue live. The baseline score is exactly the deployed hybrid, and the modified "
    "score adds a content term driven by the genre sliders:",
    body,
))
story.append(Paragraph("<b>Baseline:</b> z(SVD) + lambda * z(popularity)", formula))
story.append(Paragraph(
    "<b>Modified:</b> z(SVD) + lambda_slider * z(popularity) + gamma * z(M @ e)",
    formula,
))
story.append(Paragraph(
    "M is the trained item x genre matrix (L2-normalised rows) from the genre content model; e is the "
    "L2-normalised vector of six genre sliders (Action, Comedy, Drama, Sci-Fi, Romance, Horror, each "
    "-1 ... +1). Rated movies are masked out exactly as in the model. With the default lambda and zero "
    "emphasis the modified list is identical to the hybrid (10/10 overlap), which the verifier asserts "
    "against hybrid.recommend.",
    body,
))
story.append(Paragraph(
    "The tab exposes the popularity weight lambda (0-6), content strength gamma (0-3), the six genre "
    "sliders, list length (5-20) and three presets (Action over romance, Ignore popularity, Sci-Fi "
    "night). Every scenario compares which picks changed and overlap@10, mean training popularity of "
    "the picks, mean SVD-predicted rating, held-out NDCG@10 (test ratings &gt;= 3.5, catalogue items "
    "only), the genre mix of the top-10, a rank-movement and genre-share figure, and an auto-written "
    "interpretation.",
    body,
))
wi_rows = [
    [Paragraph("Scenario", p82h), Paragraph("Settings", p82h), Paragraph("Picks kept", p82hc),
     Paragraph("Mean popularity", p82hc), Paragraph("NDCG@10", p82hc), Paragraph("Genre shift", p82h)],
    [Paragraph("Baseline", p82), Paragraph("lambda = 3.0, no emphasis", p82),
     Paragraph("10/10 (identity)", p82c), Paragraph("197", p82c), Paragraph("0.249", p82c),
     Paragraph("none", p82)],
    [Paragraph("Action over romance", p82),
     Paragraph("lambda = 3.0, gamma = 1.5, Action +1, Romance -1", p82),
     Paragraph("6/10", p82c), Paragraph("197 -&gt; 174", p82c), Paragraph("0.249 -&gt; 0.238", p82c),
     Paragraph("Action 20% -&gt; 60%", p82)],
    [Paragraph("Ignore popularity", p82), Paragraph("lambda = 0.0", p82),
     Paragraph("1/10", p82c), Paragraph("197 -&gt; 79", p82c), Paragraph("0.249 -&gt; 0.069", p82c),
     Paragraph("Drama 50% -&gt; 70%, Fantasy -40%", p82)],
    [Paragraph("Sci-Fi night", p82),
     Paragraph("lambda = 3.0, gamma = 2.5, Sci-Fi +1, Horror -1", p82),
     Paragraph("1/10", p82c), Paragraph("197 -&gt; 133", p82c), Paragraph("0.249 -&gt; 0.324", p82c),
     Paragraph("Sci-Fi 10% -&gt; 100%", p82)],
]
t7 = Table(wi_rows, colWidths=[82.0, 134.0, 50.0, 64.0, 68.0, 106.5], hAlign="CENTER", repeatRows=1)
t7_style = [
    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
    ("GRID", (0, 0), (-1, -1), 0.4, GRID),
    ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ("TOPPADDING", (0, 0), (-1, -1), 3),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
]
for r in range(2, len(wi_rows), 2):
    t7_style.append(("BACKGROUND", (0, r), (-1, r), ALT))
t7.setStyle(TableStyle(t7_style))
story.append(table_block(t7, (
    "Table 7. What-if scenarios in the deployed app (user 1, 186 training ratings, 36 relevant test "
    "movies). The baseline preset reproduces the hybrid exactly; every scenario is recomputed by "
    "scripts/verify_bonus.py."
)))
story.append(fig("24_bonus_whatif.png", 450.0, (
    "Figure 12. Deployed What-if tab after the Sci-Fi night preset (lambda = 3.0, gamma = 2.5, Sci-Fi "
    "+1, Horror -1): baseline and modified top-10 side by side with picks changed, mean popularity, "
    "held-out NDCG@10 and genre shift."
)))
for item in [
    "<b>Removing the popularity prior</b> pushes the list towards SVD's niche favourites: the picks "
    "become much less popular and, for this user, held-out NDCG drops. This mirrors the aggregate "
    "result that popularity is hard to beat on small MovieLens.",
    "<b>Adding a genre emphasis</b> works as intended: the requested genre dominates the top-10 "
    "(Action 60%, Sci-Fi 100%) and the list moves away from safe titles. For this particular user the "
    "Sci-Fi shift happens to improve held-out NDCG; one user is not evidence of a general effect.",
    "<b>The identity preset</b> (default lambda, zero emphasis) reproduces the deployed hybrid "
    "exactly, which validates the simulator's scoring path.",
]:
    story.append(Paragraph(item, bullet, bulletText="\u2022"))
story.append(KeepTogether([
    fig("25_bonus_whatif_interpretation.png", 425.2, (
        "Figure 13. Auto-written interpretation for the Ignore popularity preset (lambda = 0.0), including "
        "the causation disclaimer shown in the app."
    )),
    Paragraph(
        "<b>Model predictions do not establish causation.</b> The simulator shows how the trained scoring "
        "function re-ranks the catalogue under changed inputs. It does not claim that changing a real "
        "user's taste would cause these rating or engagement outcomes, and the held-out NDCG of a single "
        "user is noisy.",
        body,
    ),
]))

# ---- 11. Conclusion --------------------------------------------------------
story.append(Paragraph("11. Conclusion", h1))
story.append(Paragraph(
    "On a small explicit-feedback dataset, the biggest lesson is that a well-built popularity blend is "
    "hard to beat. Our hybrid SVD+popularity model wins every ranking metric we measured while keeping "
    "SVD's rating accuracy, but it does so by concentrating on a narrow, safe slice of the catalogue. "
    "The segmentation and cold-start results explain where that model fails and what to build next: "
    "onboarding taste inputs, learned content embeddings, and a diversity-aware re-ranker. On top of "
    "the deployed app, the two bonus extensions make the model inspectable: the assistant answers "
    "questions from project evidence and refuses when the evidence is missing, and the what-if "
    "simulator shows how the same scoring function re-ranks the catalogue under changed popularity "
    "weights and genre emphasis, without claiming causation. All code, figures and the app are "
    "reproducible from the repository, and the app is live at " + link(LIVE_URL) + " so the model can "
    "be tried directly.",
    body,
))

story.append(Paragraph("References", h2))
for ref in [
    "F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4.",
    "GroupLens Research. MovieLens latest datasets. https://grouplens.org/datasets/movielens/latest/",
    "Yehuda Koren, Robert Bell, Chris Volinsky. 2009. Matrix Factorization Techniques for Recommender Systems. IEEE Computer.",
    "Badrul Sarwar et al. 2001. Item-based collaborative filtering recommendation algorithms. WWW.",
    "Streamlit documentation. https://docs.streamlit.io",
]:
    story.append(Paragraph(ref, refs))

# ---------------------------------------------------------------------------
# document
# ---------------------------------------------------------------------------

def on_page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(FOOT_LINE)
    canvas.setLineWidth(1)
    canvas.line(51, PAGE_H - 806.5, 544.3, PAGE_H - 806.5)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(FOOT_GRAY)
    canvas.drawString(51, PAGE_H - 816.4, "AIE323 Data Mining - Project 5: Movie Recommendation & Audience Mining")
    canvas.drawRightString(544.3, PAGE_H - 816.4, str(doc.page))
    canvas.restoreState()


def build():
    doc = BaseDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=MARGIN_L,
        rightMargin=MARGIN_R,
        topMargin=MARGIN_T,
        bottomMargin=MARGIN_B,
        title="MovieLens Recommender & Audience Mining - AIE323 Project Report",
        author="Yousif Emad, Ahmed Walid, Judy Mohamed, Youssef Nabil, Youssef Ahmed, Mohamed Salama",
        subject="AIE323 Data Mining - Project 5",
    )
    frame = Frame(
        MARGIN_L, MARGIN_B, FRAME_W, PAGE_H - MARGIN_T - MARGIN_B,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, id="main",
    )
    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=on_page)])
    doc.build(story)


if __name__ == "__main__":
    build()
    print("wrote", OUT)

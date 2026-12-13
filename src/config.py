from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "ml-latest-small"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_FRACTION = 0.2
MIN_TRAIN_RATINGS = 5
RELEVANT_RATING = 3.5
TOP_K = 10
CANDIDATE_K = 100

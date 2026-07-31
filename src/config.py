from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "synthetic_fraud_dataset.csv"

PROCESSED_DIR = DATA_DIR / "processed"
SELECTED_FEATURES_PATH = PROCESSED_DIR / "selected_features.csv"   # output of EDA.ipynb

X_TRAIN_PATH = PROCESSED_DIR / "X_train.csv"
X_TEST_PATH = PROCESSED_DIR / "X_test.csv"
Y_TRAIN_PATH = PROCESSED_DIR / "y_train.csv"
Y_TEST_PATH = PROCESSED_DIR / "y_test.csv"
SCALER_PATH = PROCESSED_DIR / "scaler.joblib"

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_TABLE_PATH = RESULTS_DIR / "results.csv"
CONFUSION_MATRICES_PATH = RESULTS_DIR / "confusion_matrices.joblib"
ROC_SCORES_PATH = RESULTS_DIR / "roc_scores.joblib"
CLASSIFICATION_REPORTS_PATH = RESULTS_DIR / "classification_reports.txt"

IMAGES_DIR = PROJECT_ROOT / "images"

# ---------------------------------------------------------------------------
# Feature selection (decided in EDA.ipynb)
# ---------------------------------------------------------------------------
TARGET_COL = "is_fraud"
NUMERIC_FEATURES = ["amount", "device_risk_score", "ip_risk_score", "hour"]
CATEGORICAL_FEATURES = ["country"]
SELECTED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]

# ---------------------------------------------------------------------------
# Train/test split & model hyperparameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
CONTAMINATION = 0.05

LOF_N_NEIGHBORS = 10
KNN_K = 3

MODEL_NAMES = {
    "isolation_forest": "Isolation Forest",
    "LocalOutlierFactor": "LocalOutlierFactor",
    "OneClassSVM": "OneClassSVM",
    "KNN": "KNN",
}


def ensure_dirs():
    """Create every directory this config points to, if it doesn't exist yet."""
    for path in [
        DATA_DIR / "raw",
        PROCESSED_DIR,
        RESULTS_DIR,
        IMAGES_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)

"""
Trains all four anomaly-detection models (Isolation Forest, LOF, One-Class
SVM, KNN-distance), evaluates each on train and test sets, and persists
everything needed for comparison later:

    results/results.csv                 -> metrics table (one row per model)
    results/confusion_matrices.joblib   -> {model_name: test confusion matrix}
    results/roc_scores.joblib           -> {model_name: test anomaly scores}
    results/classification_reports.txt  -> full text reports for every model

Run directly:
    python src/train.py
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

import config

# Collects "model_name -> classification_report string" so it can be written
# to disk once, instead of only being printed during the run.
_report_log = {}


# ---------------------------------------------------------------------------
# Shared evaluation helpers
# ---------------------------------------------------------------------------
def evaluate_model(y_true, y_pred, scores) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, scores),
    }


def report_and_confusion(y_true, y_pred, model_name, split_name="TEST"):
    report_str = classification_report(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    header = f"=== {model_name} — {split_name} classification report ==="
    cm_block = f"{split_name} confusion matrix ([[TN FP],[FN TP]]):\n{cm}"
    full_text = f"{header}\n{report_str}\n{cm_block}\n"

    print("\n" + full_text)
    _report_log[model_name] = full_text

    return cm


def _prefix_metrics(metrics: dict, prefix: str) -> dict:
    return {f"{prefix}_{k}": v for k, v in (metrics or {}).items()}


# ---------------------------------------------------------------------------
# Model runners — each fits on train, scores/predicts train + test,
# times train and test scoring separately, and returns (result_row, test
# anomaly scores, test confusion matrix).
# ---------------------------------------------------------------------------
def run_isolation_forest(X_train, X_test, y_train, y_test, con, model_name):
    start = time.time()
    model = IsolationForest(contamination=con, random_state=config.RANDOM_STATE)
    model.fit(X_train)
    train_time = time.time() - start

    train_scores = -model.decision_function(X_train)
    y_train_pred = (model.predict(X_train) == -1).astype(int)

    start = time.time()
    test_scores = -model.decision_function(X_test)
    y_test_pred = (model.predict(X_test) == -1).astype(int)
    test_time = time.time() - start

    return _finalize(
        model_name, train_time, test_time,
        y_train, y_train_pred, train_scores,
        y_test, y_test_pred, test_scores,
    )


def run_lof(X_train, X_test, y_train, y_test, model_name, con, n_neighbors=config.LOF_N_NEIGHBORS):
    start = time.time()
    model = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=con, novelty=True)
    model.fit(X_train)
    train_time = time.time() - start

    train_scores = -model.decision_function(X_train)
    y_train_pred = (model.predict(X_train) == -1).astype(int)

    start = time.time()
    test_scores = -model.decision_function(X_test)
    y_test_pred = (model.predict(X_test) == -1).astype(int)
    test_time = time.time() - start

    return _finalize(
        model_name, train_time, test_time,
        y_train, y_train_pred, train_scores,
        y_test, y_test_pred, test_scores,
    )


def run_oneclass_svm(X_train, X_test, y_train, y_test, con, model_name):
    start = time.time()
    model = OneClassSVM(nu=con, kernel="rbf", gamma="scale")
    model.fit(X_train)
    train_time = time.time() - start

    train_scores = -model.decision_function(X_train)
    y_train_pred = (model.predict(X_train) == -1).astype(int)

    start = time.time()
    test_scores = -model.decision_function(X_test)
    y_test_pred = (model.predict(X_test) == -1).astype(int)
    test_time = time.time() - start

    return _finalize(
        model_name, train_time, test_time,
        y_train, y_train_pred, train_scores,
        y_test, y_test_pred, test_scores,
    )


def run_knn(X_train, X_test, y_train, y_test, model_name, con, k=config.KNN_K):
    start = time.time()
    knn = NearestNeighbors(n_neighbors=k)
    knn.fit(X_train)
    train_time = time.time() - start

    # k+1 on the train set because a point is its own nearest neighbor;
    # drop that self-distance so the train score isn't artificially low.
    train_distances, _ = knn.kneighbors(X_train, n_neighbors=k + 1)
    train_scores = train_distances[:, 1:].mean(axis=1)
    train_threshold = np.quantile(train_scores, 1 - con)
    y_train_pred = (train_scores >= train_threshold).astype(int)

    start = time.time()
    test_distances, _ = knn.kneighbors(X_test)
    test_scores = test_distances.mean(axis=1)
    test_threshold = np.quantile(test_scores, 1 - con)
    y_test_pred = (test_scores >= test_threshold).astype(int)
    test_time = time.time() - start

    return _finalize(
        model_name, train_time, test_time,
        y_train, y_train_pred, train_scores,
        y_test, y_test_pred, test_scores,
    )


def _finalize(model_name, train_time, test_time,
              y_train, y_train_pred, train_scores,
              y_test, y_test_pred, test_scores):
    train_metrics = evaluate_model(y_train, y_train_pred, train_scores) if y_train is not None else {}
    test_metrics = evaluate_model(y_test, y_test_pred, test_scores)

    cm = report_and_confusion(y_test, y_test_pred, model_name, "TEST")

    result = {
        "model": model_name,
        "train_time": train_time,
        "test_time": test_time,
        **_prefix_metrics(train_metrics, "train"),
        **_prefix_metrics(test_metrics, "test"),
    }
    return result, test_scores, cm


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def load_processed_data():
    for path in [config.X_TRAIN_PATH, config.X_TEST_PATH, config.Y_TRAIN_PATH, config.Y_TEST_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run src/scaling.py first to generate "
                f"the processed train/test splits."
            )

    X_train = pd.read_csv(config.X_TRAIN_PATH)
    X_test = pd.read_csv(config.X_TEST_PATH)
    y_train = pd.read_csv(config.Y_TRAIN_PATH).iloc[:, 0]
    y_test = pd.read_csv(config.Y_TEST_PATH).iloc[:, 0]
    return X_train, X_test, y_train, y_test


def run_all_models(X_train, X_test, y_train, y_test):
    results, roc_scores, confusion_mats = {}, {}, {}

    res, scores, cm = run_isolation_forest(
        X_train, X_test, y_train, y_test,
        con=config.CONTAMINATION, model_name="IF_raw",
    )
    results[config.MODEL_NAMES["isolation_forest"]] = res
    roc_scores[config.MODEL_NAMES["isolation_forest"]] = scores
    confusion_mats[config.MODEL_NAMES["isolation_forest"]] = cm

    res, scores, cm = run_lof(
        X_train, X_test, y_train, y_test,
        con=config.CONTAMINATION, model_name="LOF_raw", n_neighbors=config.LOF_N_NEIGHBORS,
    )
    results[config.MODEL_NAMES["lof"]] = res
    roc_scores[config.MODEL_NAMES["lof"]] = scores
    confusion_mats[config.MODEL_NAMES["lof"]] = cm

    res, scores, cm = run_oneclass_svm(
        X_train, X_test, y_train, y_test,
        config.CONTAMINATION, "OCSVM_raw",
    )
    results[config.MODEL_NAMES["ocsvm"]] = res
    roc_scores[config.MODEL_NAMES["ocsvm"]] = scores
    confusion_mats[config.MODEL_NAMES["ocsvm"]] = cm

    res, scores, cm = run_knn(
        X_train, X_test, y_train, y_test,
        "KNN_raw", config.CONTAMINATION, k=config.KNN_K,
    )
    results[config.MODEL_NAMES["knn"]] = res
    roc_scores[config.MODEL_NAMES["knn"]] = scores
    confusion_mats[config.MODEL_NAMES["knn"]] = cm

    return results, roc_scores, confusion_mats


def save_results(results, roc_scores, confusion_mats):
    config.ensure_dirs()

    results_df = pd.DataFrame(results).T
    results_df = results_df.sort_values("test_f1", ascending=False)
    results_df.to_csv(config.RESULTS_TABLE_PATH)

    joblib.dump(confusion_mats, config.CONFUSION_MATRICES_PATH)
    joblib.dump(roc_scores, config.ROC_SCORES_PATH)

    with open(config.CLASSIFICATION_REPORTS_PATH, "w") as f:
        for model_name, text in _report_log.items():
            f.write(text + "\n")

    print(f"\nSaved results table   -> {config.RESULTS_TABLE_PATH}")
    print(f"Saved confusion mats  -> {config.CONFUSION_MATRICES_PATH}")
    print(f"Saved ROC scores      -> {config.ROC_SCORES_PATH}")
    print(f"Saved class. reports  -> {config.CLASSIFICATION_REPORTS_PATH}")

    return results_df


def run():
    X_train, X_test, y_train, y_test = load_processed_data()
    results, roc_scores, confusion_mats = run_all_models(X_train, X_test, y_train, y_test)
    results_df = save_results(results, roc_scores, confusion_mats)
    print("\n", results_df)
    return results_df


if __name__ == "__main__":
    run()

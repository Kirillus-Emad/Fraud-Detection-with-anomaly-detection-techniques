# Fraud Detection — Anomaly Detection Pipeline

## Structure

```
data/
  raw/                    <- put synthetic_fraud_dataset.csv here
  processed/              <- generated: selected_features.csv, X_train/X_test/y_train/y_test, scaler.joblib
src/
  config.py               <- every path & hyperparameter, in one place
  scaling.py               <- encode + split + scale, saves processed data
  train.py                 <- fits IF / LOF / OCSVM / KNN, evaluates, saves results
results/
  results.csv                    <- metrics table (train + test, per model)
  confusion_matrices.joblib      <- {model_name: test confusion matrix}
  roc_scores.joblib              <- {model_name: test anomaly scores}
  classification_reports.txt     <- full sklearn classification reports
images/                    <- all saved plots (EDA + comparison)
EDA.ipynb                  <- data cleaning, EDA, feature selection -> saves selected_features.csv
compare_models.ipynb       <- loads results/, prints reports, builds comparison plots
```

## How to run

1. Put `synthetic_fraud_dataset.csv` in `data/raw/`.
2. Run `EDA.ipynb` top to bottom. It cleans the data, explores it, selects
   features, and saves `data/processed/selected_features.csv`.
3. From the project root:
   ```bash
   python src/scaling.py   # encode + split + scale -> data/processed/
   python src/train.py     # fit all 4 models, evaluate, save -> results/
   ```
4. Run `compare_models.ipynb` top to bottom. It loads everything from
   `results/`, prints the classification report for every model, and
   builds the confusion-matrix grid, ROC curves, and train-vs-test
   comparison bar chart (saved to `images/`).

## Notes

- All paths and hyperparameters (`CONTAMINATION`, `TEST_SIZE`,
  `RANDOM_STATE`, feature lists, etc.) live in `src/config.py`. Change
  them there rather than in the notebooks or scripts.
- `train.py` evaluates every model on **both** train and test sets
  (`train_f1` vs `test_f1`, `train_auc` vs `test_auc`, etc.) — a large
  gap between the two is a sign of overfitting to the training
  distribution.
- `train_time` and `test_time` are tracked separately per model, useful
  for picking a model under latency constraints (e.g. real-time
  inference vs. periodic retraining).

### Conclusion and Model Recommendation

Based on the experimental results, `Isolation Forest` and `KNN` are the top-performing anomaly detection models. <br>

We will choose `KNN` model as it requires the least training time, making it advantageous in scenarios where frequent retraining is necessary to adapt to changes in data distribution or concept drift.
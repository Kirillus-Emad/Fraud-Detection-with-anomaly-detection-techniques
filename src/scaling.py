"""
Takes the feature-selected dataframe produced by EDA.ipynb, one-hot encodes
the categorical column, splits into train/test, scales the numeric columns,
and persists everything to data/processed/ so train.py never has to repeat
this work.

Run directly:
    python src/scaling.py
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import config


def load_selected_features(path=config.SELECTED_FEATURES_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run EDA.ipynb first — it saves the "
            f"feature-selected dataframe to this path."
        )
    return pd.read_csv(path)


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df, columns=config.CATEGORICAL_FEATURES, drop_first=False)


def split_data(df_encoded: pd.DataFrame):
    X = df_encoded.drop(columns=[config.TARGET_COL])
    y = df_encoded[config.TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
        shuffle=True,
    )
    return X_train, X_test, y_train, y_test


def scale_numeric_columns(X_train, X_test, numeric_cols=config.NUMERIC_FEATURES):

    X_train = X_train.copy()
    X_test = X_test.copy()

    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

    return X_train, X_test, scaler


def save_outputs(X_train, X_test, y_train, y_test, scaler):
    config.ensure_dirs()
    X_train.to_csv(config.X_TRAIN_PATH, index=False)
    X_test.to_csv(config.X_TEST_PATH, index=False)
    y_train.to_csv(config.Y_TRAIN_PATH, index=False)
    y_test.to_csv(config.Y_TEST_PATH, index=False)
    joblib.dump(scaler, config.SCALER_PATH)


def run():
    df = load_selected_features()
    df_encoded = encode_categoricals(df)

    X_train, X_test, y_train, y_test = split_data(df_encoded)
    X_train, X_test, scaler = scale_numeric_columns(X_train, X_test)

    save_outputs(X_train, X_test, y_train, y_test, scaler)

    print(f"X_train: {X_train.shape}  X_test: {X_test.shape}")
    print(f"Saved processed train/test splits + scaler to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    run()

"""Optional 14-input experiment; results do not replace the shipped dashboard models.
Run after build_features.py. Scores belong to the rebuilt data, not the old reports.
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from source.paths import FEATURES_REBUILT, MODELS, ML_REPORTS

DATA_PATH = ROOT / FEATURES_REBUILT
MODELS_DIR = ROOT / MODELS / "retrained"
REPORTS_DIR = ROOT / ML_REPORTS / "retrained"

FEATURE_COLS = [
    "return",
    "return_5d",
    "return_20d",
    "volatility_20",
    "rsi_14",
    "volume_change",
    "volume_z20",
    "intraday_range",
    "close_vs_ma20",
    "close_vs_ma50",
    "ma20_vs_ma50",
    "excess_return_1d",
    "excess_return_5d",
    "sector_excess_return",
]

def build_expanding_splits(dates: pd.Series, n_splits: int = 3, embargo_days: int = 1):
    unique_dates = np.sort(dates.unique())
    fold_size = len(unique_dates) // (n_splits + 1)
    splits = []
    for k in range(1, n_splits + 1):
        val_start_idx = k * fold_size
        val_end_idx = (k + 1) * fold_size if k < n_splits else len(unique_dates)
        train_end_idx = val_start_idx - embargo_days
        if train_end_idx <= 0:
            continue
        train_mask = dates.isin(unique_dates[:train_end_idx]).to_numpy()
        val_mask = dates.isin(unique_dates[val_start_idx:val_end_idx]).to_numpy()
        splits.append((np.where(train_mask)[0], np.where(val_mask)[0]))
    return splits

def run_ml_comparison():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Run python source/build_features.py first. The rebuilt experiment uses separate files.")
    df = pd.read_csv(DATA_PATH, parse_dates=["date", "next_date"])
    df = df.replace([np.inf, -np.inf], np.nan).sort_values(["date", "symbol"])
    df = df[df["symbol"] != "^GSPC"].copy()
    df["close_vs_ma20"] = df["close"] / df["ma_20"] - 1.0
    df["close_vs_ma50"] = df["close"] / df["ma_50"] - 1.0
    df["ma20_vs_ma50"] = df["ma_20"] / df["ma_50"] - 1.0

    train_df = df[(df["date"] < "2023-01-01") & (df["next_date"] < "2023-01-01")].reset_index(drop=True)
    test_df = df[df["date"] >= "2023-01-01"].reset_index(drop=True)

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"].to_numpy()
    cv_splits = build_expanding_splits(train_df["date"], n_splits=3, embargo_days=1)

    candidates = {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.01, max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=8, min_samples_leaf=100, n_jobs=-1, random_state=42
            )),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=200, max_depth=5, learning_rate=0.03, min_samples_leaf=200, random_state=42
        ),
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    # Baseline: Always predict majority class (Up = 1)
    base_prob = np.full_like(y_test, fill_value=y_train.mean(), dtype=float)
    base_pred = np.full_like(y_test, int(y_train.mean() >= 0.5))
    results.append({
        "model": "majority_baseline",
        "cv_roc_auc": 0.5000,
        "test_roc_auc": roc_auc_score(y_test, base_prob),
        "test_accuracy": accuracy_score(y_test, base_pred),
        "test_balanced_acc": balanced_accuracy_score(y_test, base_pred),
        "test_f1": f1_score(y_test, base_pred),
        "test_log_loss": log_loss(y_test, base_prob),
        "test_brier": brier_score_loss(y_test, base_prob),
    })

    for name, model in candidates.items():
        cv_aucs = []
        for tr_idx, va_idx in cv_splits:
            boundary = train_df.iloc[va_idx]["date"].min()
            tr_idx = tr_idx[(train_df.iloc[tr_idx]["next_date"] < boundary).to_numpy()]
            model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            va_probs = model.predict_proba(X_train.iloc[va_idx])[:, 1]
            cv_aucs.append(roc_auc_score(y_train[va_idx], va_probs))

        model.fit(X_train, y_train)
        test_probs = model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= 0.5).astype(int)

        joblib.dump({"model": model, "features": FEATURE_COLS,
                     "split_date": "2023-01-01", "dataset": DATA_PATH.name},
                    MODELS_DIR / f"{name}.joblib")
        results.append({
            "model": name,
            "cv_roc_auc": float(np.mean(cv_aucs)),
            "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
            "test_accuracy": float(accuracy_score(y_test, test_preds)),
            "test_balanced_acc": float(balanced_accuracy_score(y_test, test_preds)),
            "test_f1": float(f1_score(y_test, test_preds)),
            "test_log_loss": float(log_loss(y_test, test_probs)),
            "test_brier": float(brier_score_loss(y_test, test_probs)),
        })

    results_df = pd.DataFrame(results)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    run_ml_comparison()
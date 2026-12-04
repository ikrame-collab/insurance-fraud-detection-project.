"""Train the tabular Random Forest on fraud_oracle.csv.

Run from the project root:  python src/models/train_tabular.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "data" / "raw" / "tabular" / "fraud_oracle.csv"
MODEL_PATH = ROOT / "models" / "rf_pipeline.pkl"
THRESHOLD_PATH = ROOT / "models" / "rf_threshold.json"
REPORT_PATH = ROOT / "reports" / "tabular_metrics.json"

TARGET = "FraudFound_P"
ID_COLUMNS = ["PolicyNumber"]  # identifier, must not be a feature
NUMERIC = ["WeekOfMonth", "WeekOfMonthClaimed", "Age", "RepNumber",
           "Deductible", "DriverRating", "Year"]
SEED = 42


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(CSV)
    df = df.drop(columns=ID_COLUMNS)
    # "0" is a placeholder for a missing day/month, not a real value.
    for col in ("DayOfWeekClaimed", "MonthClaimed"):
        df[col] = df[col].replace("0", np.nan)
    y = df.pop(TARGET).astype(int)
    return df, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = [c for c in X.columns if c not in NUMERIC]
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])
    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
        n_jobs=-1, random_state=SEED,
    )
    return Pipeline([("preprocess", pre), ("model", model)])


def choose_threshold(y_true: np.ndarray, proba: np.ndarray, beta: float = 2.0) -> float:
    """Threshold that maximises F-beta (beta=2 favours recall) on the given scores."""
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = proba >= t
        tp = np.sum(pred & (y_true == 1))
        p = tp / max(pred.sum(), 1)
        r = tp / max((y_true == 1).sum(), 1)
        f = 0.0 if p + r == 0 else (1 + beta**2) * p * r / (beta**2 * p + r)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def main() -> None:
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"train={len(X_train)}  test={len(X_test)}  "
          f"fraud rate train={y_train.mean():.3f} test={y_test.mean():.3f}")

    pipe = build_pipeline(X_train)

    # Threshold is chosen on out-of-fold predictions of the TRAIN set only,
    # so the test set stays untouched until the final evaluation.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = choose_threshold(y_train.to_numpy(), oof)
    print(f"threshold (CV, F2) = {threshold:.2f}")

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    metrics = {
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
        "pr_auc_random_baseline": round(float(y_test.mean()), 4),
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "threshold": round(threshold, 2),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n_train": len(X_train), "n_test": len(X_test),
    }
    print(json.dumps(metrics, indent=2))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    THRESHOLD_PATH.write_text(json.dumps({"threshold": threshold}))
    REPORT_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"saved {MODEL_PATH.name} ({MODEL_PATH.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
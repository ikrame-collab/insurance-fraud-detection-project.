"""Text fraud baseline: TF-IDF + Naive Bayes on the claim reports.

Run from the project root:  python src/models/train_text.py

test_claims.csv has no fraud cases (fraud rate 0), so it cannot be used for
evaluation. The model is evaluated with repeated stratified cross-validation
on train_claims.csv only.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = ROOT / "data" / "raw" / "text" / "train_claims.csv"
TEST_CSV = ROOT / "data" / "raw" / "text" / "test_claims.csv"
MODEL_PATH = ROOT / "models" / "nb_text.pkl"
REPORT_PATH = ROOT / "reports" / "text_metrics.json"
TEXT, TARGET = "Description", "FraudLabel"
SEED = 42


def build_pipeline(alpha: float = 1.0) -> Pipeline:
    # Letters only: dollar amounts are not used, the model must rely on wording.
    vec = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
                          ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    return Pipeline([("tfidf", vec), ("nb", MultinomialNB(alpha=alpha))])


def main() -> None:
    train = pd.read_csv(TRAIN_CSV).dropna(subset=[TEXT, TARGET])
    X, y = train[TEXT].astype(str), train[TARGET].astype(int)
    n_pos = int(y.sum())
    print(f"train: {len(train)} claims, {n_pos} fraud ({y.mean():.1%})")
    if TEST_CSV.exists():
        test_rate = pd.read_csv(TEST_CSV)[TARGET].mean()
        print(f"test_claims.csv fraud rate = {test_rate:.3f} "
              f"({'no fraud labels: not used for evaluation' if test_rate == 0 else 'ok'})")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

    def evaluate(model):
        s = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1)
        return {k: (round(float(np.mean(s[f"test_{k}"])), 4),
                    round(float(np.std(s[f"test_{k}"])), 4)) for k in scoring}

    results = {"n_claims": len(train), "n_fraud": n_pos,
               "pr_auc_random_baseline": round(float(y.mean()), 4)}
    for alpha in (0.1, 0.5, 1.0):
        results[f"naive_bayes_alpha_{alpha}"] = evaluate(build_pipeline(alpha))
    results["dummy_baseline"] = evaluate(Pipeline([
        ("tfidf", TfidfVectorizer()), ("clf", DummyClassifier(strategy="prior"))]))
    print(json.dumps(results, indent=2))
    print("(values are [mean, std] over 25 cross-validation folds)")

    pipe = build_pipeline(1.0).fit(X, y)
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    diff = pipe.named_steps["nb"].feature_log_prob_[1] - pipe.named_steps["nb"].feature_log_prob_[0]
    print("words pointing to fraud    :", ", ".join(vocab[np.argsort(diff)[-10:][::-1]]))
    print("words pointing to non-fraud:", ", ".join(vocab[np.argsort(diff)[:10]]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH, compress=3)
    REPORT_PATH.write_text(json.dumps(results, indent=2))
    print(f"saved {MODEL_PATH.name} and {REPORT_PATH.name}")


if __name__ == "__main__":
    main()

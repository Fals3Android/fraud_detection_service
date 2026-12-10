"""Train a few baseline models and log simple metrics."""

import json
import pathlib
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from sklearn.experimental import enable_hist_gradient_boosting
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.svm import SVC

from .preprocess import (
    load_raw,
    split_features_target,
    train_test,
    standardize,
    balance_samples,
)

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
OUTPUT_PATH = DATA_DIR / "metrics.json"


def main():
    df = load_raw()
    X, y = split_features_target(df)

    # Train/validation split
    X_train, X_val, y_train, y_val = train_test(X, y)

    # Balance the training data (oversample fraud)
    X_train_bal, y_train_bal = balance_samples(X_train, y_train, strategy="over")

    # Standardize
    X_train_std, X_val_std = standardize(X_train_bal, X_val)

    # ------- Models -------------------------------------------------
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1, verbose=1
        ),
        "Histogram": HistGradientBoostingClassifier(
            max_depth=8, learning_rate=0.1, max_bins=255, random_state=42, verbose=1
        ),
        # This training model hangs on a standard laptop
        # "SVC (rbf, class_weight=balanced)": SVC(
        #    kernel="rbf", probability=True, class_weight="balanced", random_state=42
        # ),
    }

    results = {}
    for name, clf in models.items():
        clf.fit(X_train_std, y_train_bal)
        probs = clf.predict_proba(X_val_std)[:, 1]
        preds = clf.predict(X_val_std)

        auc = roc_auc_score(y_val, probs)
        report = classification_report(y_val, preds, output_dict=True)
        cm = confusion_matrix(y_val, preds).tolist()

        results[name] = {
            "auc": auc,
            "classification_report": report,
            "confusion_matrix": cm,
        }

    # Persist metrics
    (DATA_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"Saved metrics to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

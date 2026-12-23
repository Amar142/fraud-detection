"""Train, compare, tune, evaluate and save.  Run: python -m src.train --data creditcard.csv"""
import argparse
import json
import platform
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (METRICS_PATH, MODEL_PATH, RANDOM_STATE, ROOT, SAMPLE_PATH,
                        TARGET)
from src.data import add_features, load_training_data

# Model name -> (model, settings to try during tuning)
MODELS = {
    "Logistic Regression": (
        LogisticRegression(class_weight="balanced", max_iter=2000),
        {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (
        DecisionTreeClassifier(class_weight="balanced", max_depth=5,
                               random_state=RANDOM_STATE),
        {"model__max_depth": [3, 5, 8, 12], "model__min_samples_leaf": [1, 10, 50]}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced",
                               n_jobs=-1, random_state=RANDOM_STATE),
        {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [1, 5, 20]}),
}


def make_pipeline(model):
    """Preprocessing inside the pipeline prevents leakage, and the app
    applies exactly the same steps as training."""
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("scale", StandardScaler()),
                     ("model", model)])


def write_deploy_files():
    """Pin the training versions so the saved model loads on the server."""
    packages = ["streamlit", "scikit-learn", "pandas", "numpy", "joblib"]
    (ROOT / "requirements.txt").write_text(
        "".join(f"{p}=={version(p)}\n" for p in packages))
    (ROOT / ".python-version").write_text(platform.python_version() + "\n")


def main(data_path):
    X, y = load_training_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    # 1. Compare models on training data only (PR-AUC suits rare fraud).
    comparison = []
    for name, (model, _) in MODELS.items():
        s = cross_validate(make_pipeline(model), X_train, y_train, cv=cv,
                           scoring="average_precision", return_train_score=True)
        comparison.append({"model": name,
                           "train_pr_auc": float(s["train_score"].mean()),
                           "cv_pr_auc": float(s["test_score"].mean())})
        print(comparison[-1])
    best_name = max(comparison, key=lambda r: r["cv_pr_auc"])["model"]

    # 2. Tune the winner, with and without the engineered features.
    model, params = MODELS[best_name]
    params = {**params, "features": [FunctionTransformer(add_features), "passthrough"]}
    search = RandomizedSearchCV(make_pipeline(model), params, n_iter=6, cv=cv,
                                scoring="average_precision", random_state=RANDOM_STATE)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    print("Best model:", best_name, search.best_params_)

    # 3. Choose the threshold from out-of-fold training predictions.
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    threshold = float(t[np.argmax(f1[:-1])])

    # 4. Evaluate on the untouched test set.
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    test = {"precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred)),
            "f1": float(f1_score(y_test, pred)),
            "pr_auc": float(average_precision_score(y_test, proba))}
    print("Threshold:", threshold, "\nTest:", test)

    # Extra check: train on the earlier 80% of time, test on the later 20%.
    order = X["Time"].sort_values(kind="stable").index
    cut = int(len(order) * 0.8)
    past, future = order[:cut], order[cut:]
    late = clone(best).fit(X.loc[past], y.loc[past]).predict_proba(X.loc[future])[:, 1]
    late_pred = (late >= threshold).astype(int)
    time_test = {"precision": float(precision_score(y.loc[future], late_pred, zero_division=0)),
                 "recall": float(recall_score(y.loc[future], late_pred)),
                 "pr_auc": float(average_precision_score(y.loc[future], late)),
                 "frauds": int(y.loc[future].sum())}
    print("Time-based test:", time_test)

    # Trade-off table for display only (the threshold was chosen on training data).
    trade_off = [{"threshold": v,
                  "flagged": int((proba >= v).sum()),
                  "frauds_caught": int(((proba >= v) & (y_test == 1)).sum()),
                  "false_alarms": int(((proba >= v) & (y_test == 0)).sum())}
                 for v in [0.1, 0.3, 0.5, 0.7, 0.9]]

    # Summary of the training data for the app dashboard.
    hour = add_features(X_train)["Hour"]
    hourly = y_train.groupby(hour).mean() * 100
    overview = {"rows": len(X), "frauds": int(y.sum()),
                "median_amount_genuine": float(X_train.Amount[y_train == 0].median()),
                "median_amount_fraud": float(X_train.Amount[y_train == 1].median()),
                "fraud_rate_by_hour": hourly.tolist()}

    # 5. Which inputs does the model rely on?
    imp = permutation_importance(best, X_test, y_test, scoring="average_precision",
                                 n_repeats=3, random_state=RANDOM_STATE)
    top = pd.Series(imp.importances_mean, index=X.columns).nlargest(10)

    p, r, _ = precision_recall_curve(y_test, proba)
    curve = pd.DataFrame({"recall": r, "precision": p}).groupby("recall", as_index=False).max()
    metrics = {
        "best_model": best_name, "threshold": threshold, "test": test,
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "comparison": comparison,
        "pr_curve": curve.to_dict("list"),
        "importance": top.to_dict(),
        "time_test": time_test, "trade_off": trade_off, "overview": overview,
        "rows": {"train": len(X_train), "test": len(X_test),
                 "test_fraud": int(y_test.sum())},
    }
    for path in (MODEL_PATH, METRICS_PATH, SAMPLE_PATH):
        path.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    # Demo rows from the test set. Fraud is over-represented on purpose.
    test_df = X_test.assign(**{TARGET: y_test})
    sample = pd.concat([
        g.sample(min(len(g), 10 if label else 90), random_state=RANDOM_STATE)
        for label, g in test_df.groupby(TARGET)])
    sample.sample(frac=1, random_state=RANDOM_STATE).to_csv(SAMPLE_PATH, index=False)
    write_deploy_files()
    print("Saved model, metrics, samples and requirements.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/creditcard.csv")
    main(parser.parse_args().data)

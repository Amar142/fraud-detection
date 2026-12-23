"""Loading, validating, cleaning and feature engineering."""
import numpy as np
import pandas as pd

from src.config import FEATURES, TARGET


def validate(df):
    """Return the feature columns as numbers, or raise a clear ValueError."""
    if df.empty:
        raise ValueError("The file has no rows.")
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} row(s) have blank or non-numeric values.")
    if (X[["Time", "Amount"]] < 0).any().any():
        raise ValueError("Time and Amount cannot be negative.")
    return X


def load_training_data(path):
    """Load the data and remove exact duplicates.
    Outliers are deliberately kept: unusual transactions are often the fraud."""
    df = pd.read_csv(path).drop_duplicates()
    X = validate(df)
    y = df[TARGET]
    if set(y.unique()) != {0, 1}:
        raise ValueError("Class must contain both 0 (genuine) and 1 (fraud).")
    return X, y.astype(int)


def add_features(X):
    """Hour: position in a 24h cycle from the first transaction (not clock time).
    LogAmount: reduces the skew of Amount."""
    X = X.copy()
    X["Hour"] = (X["Time"] // 3600) % 24
    X["LogAmount"] = np.log1p(X["Amount"])
    return X

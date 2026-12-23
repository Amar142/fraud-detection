"""Prediction logic, kept separate from the user interface."""
from src.data import validate


def predict(model, df, threshold):
    """Return a copy of df with a fraud score and decision for each row."""
    out = df.copy()
    out["fraud_score"] = model.predict_proba(validate(df))[:, 1]
    out["decision"] = (out["fraud_score"] >= threshold).map(
        {True: "Flag as fraud", False: "Looks genuine"})
    return out

"""Streamlit app.  Run: streamlit run app.py"""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import METRICS_PATH, MODEL_PATH, SAMPLE_PATH, TARGET
from src.predict import predict

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")


@st.cache_resource
def load_artifacts():
    # Only load model files you created yourself: joblib files can run code.
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


try:
    model, metrics = load_artifacts()
    samples = pd.read_csv(SAMPLE_PATH)
except FileNotFoundError:
    st.error("Model files not found. Run `python -m src.train --data creditcard.csv` first.")
    st.stop()
except Exception as e:
    st.error(f"Could not load the model. Check package versions in requirements.txt. ({e})")
    st.stop()

threshold = metrics["threshold"]
st.title("🛡️ Credit Card Fraud Detection")
st.caption("Portfolio demo on anonymised data. Not for real banking decisions.")

check, batch, perf, data_tab = st.tabs(
    ["Check a transaction", "Batch scoring", "Model performance", "Data insights"])

with check:
    row_no = st.selectbox("Sample transaction (not used in training)", samples.index,
                          format_func=lambda i: f"#{i + 1}: amount {samples.Amount[i]:,.2f}")
    amount = st.number_input("Amount (you can change it)", min_value=0.0,
                             value=float(samples.Amount[row_no]), key=f"amt{row_no}")
    if st.button("Predict", type="primary"):
        row = samples.loc[[row_no]].copy()
        row["Amount"] = amount
        result = predict(model, row, threshold).iloc[0]
        show = st.error if result.decision == "Flag as fraud" else st.success
        show(result.decision)
        st.metric("Fraud score", f"{result.fraud_score:.1%}")
        st.progress(float(result.fraud_score))
        st.write(f"The transaction is flagged when the score reaches {threshold:.1%}. "
                 "The score ranks risk; it is not a calibrated probability.")
        if amount == samples.Amount[row_no]:
            st.info("Actual label: " + ("Fraud" if samples[TARGET][row_no] else "Genuine"))

with batch:
    st.write("Upload a CSV with the columns Time, V1 to V28 and Amount.")
    st.download_button("Download example CSV", samples.to_csv(index=False),
                       "example.csv", "text/csv")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            result = predict(model, pd.read_csv(file), threshold)
        except ValueError as e:  # includes unreadable or empty CSV files
            st.error(f"Cannot score this file: {e}")
        else:
            flagged = result[result.decision == "Flag as fraud"]
            a, b, c = st.columns(3)
            a.metric("Transactions", f"{len(result):,}")
            b.metric("Flagged", f"{len(flagged):,}")
            c.metric("Flagged amount", f"{flagged.Amount.sum():,.2f}")
            st.dataframe(result.sort_values("fraud_score", ascending=False)
                         [["fraud_score", "decision", "Time", "Amount"]].head(1000))
            st.download_button("Download results", result.to_csv(index=False),
                               "results.csv", "text/csv")

with perf:
    st.subheader(f"Selected model: {metrics['best_model']}")
    st.caption(f"Test set: {metrics['rows']['test']:,} transactions, "
               f"{metrics['rows']['test_fraud']} of them fraud.")
    for col, (name, value) in zip(st.columns(4), metrics["test"].items()):
        col.metric(name.replace("_", "-").upper(), f"{value:.3f}")
    left, right = st.columns(2)
    with left:
        st.write("**Confusion matrix**")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                                  index=["Actual genuine", "Actual fraud"],
                                  columns=["Predicted genuine", "Predicted fraud"]))
        st.write("**Model comparison (cross-validation)**")
        st.dataframe(pd.DataFrame(metrics["comparison"]), hide_index=True)
        st.write("A large gap between train and CV scores suggests overfitting.")
    with right:
        st.write("**Precision-recall curve**")
        st.line_chart(pd.DataFrame(metrics["pr_curve"]), x="recall", y="precision")
        st.write("**Most important inputs**")
        st.bar_chart(pd.Series(metrics["importance"]), horizontal=True)
        st.caption("V1–V28 are anonymised, so their business meaning is unknown.")

    st.write("**Threshold trade-off on the test set**")
    st.dataframe(pd.DataFrame(metrics["trade_off"]), hide_index=True)
    st.write("A lower threshold usually catches more fraud but raises more false alarms.")
    t = metrics["time_test"]
    st.write(f"**Time-based check** (train on earlier data, test on later): precision "
             f"{t['precision']:.3f}, recall {t['recall']:.3f}, PR-AUC {t['pr_auc']:.3f}, "
             f"with {t['frauds']} frauds in the later period.")

with data_tab:
    o = metrics["overview"]
    a, b, c, d = st.columns(4)
    a.metric("Transactions", f"{o['rows']:,}")
    b.metric("Frauds", f"{o['frauds']:,}")
    c.metric("Median genuine amount", f"{o['median_amount_genuine']:.2f}")
    d.metric("Median fraud amount", f"{o['median_amount_fraud']:.2f}")
    st.write("**Fraud rate (%) by hour since the first transaction** (training data)")
    st.bar_chart(pd.Series(o["fraud_rate_by_hour"], name="fraud %"))

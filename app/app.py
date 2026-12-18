"""
Streamlit app: predict churn for one telecom customer with the final model.

Run from the repository root:
    streamlit run app/app.py

Needs:
    models/best_model_xgboost.joblib      (create it with: python src/train_final_model.py)
    results/metrics/app_config.json       (created by notebook 03)
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model_xgboost.joblib"
CONFIG_PATH = ROOT / "results" / "metrics" / "app_config.json"

# Friendly names for the form fields (column names come from the dataset).
LABELS = {
    "eqpdays": "Days with current handset (eqpdays)",
    "months": "Months as a customer (months)",
    "change_mou": "Change in minutes of use (change_mou)",
    "mou_Mean": "Average monthly minutes of use (mou_Mean)",
    "totrev": "Total revenue (totrev)",
    "change_rev": "Change in revenue (change_rev)",
    "avg3mou": "Average minutes of use, last 3 months (avg3mou)",
    "hnd_price": "Handset price (hnd_price)",
    "hnd_webcap": "Handset web capability (hnd_webcap)",
    "asl_flag": "Account spending limit flag (asl_flag)",
    "area": "Area (area)",
    "dualband": "Dualband (dualband)",
}
STEPS = {"change_rev": 0.5}     # slider step; every other slider uses 1.0


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_row(config, user_inputs):
    """One-row DataFrame with ALL model columns: typical values + the user's inputs."""
    row = dict(config["defaults"])
    row.update(user_inputs)
    return pd.DataFrame([row])[config["column_order"]]


st.set_page_config(page_title="Customer Churn Predictor", page_icon="📞")
st.title("📞 Customer Churn Predictor")
st.caption("Enter a few customer details to estimate the chance that the customer will leave.")

if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Run this once from the repository root:\n\n"
        "`python src/train_final_model.py`"
    )
    st.stop()
if not CONFIG_PATH.exists():
    st.error("`results/metrics/app_config.json` not found. Run the last cell of notebook 03.")
    st.stop()

model = load_model()
config = load_config()

user_inputs = {}
with st.form("customer_form"):
    left, right = st.columns(2)

    with left:
        st.subheader("Usage and account")
        for col, rng in config["numeric_inputs"].items():
            lo, hi = math.floor(rng["min"]), math.ceil(rng["max"])
            value = min(max(rng["median"], lo), hi)
            user_inputs[col] = st.slider(
                LABELS.get(col, col),
                min_value=float(lo), max_value=float(hi),
                value=float(value), step=STEPS.get(col, 1.0),
            )

    with right:
        st.subheader("Handset and plan")
        for col, options in config["categorical_inputs"].items():
            default = config["defaults"][col]
            user_inputs[col] = st.selectbox(
                LABELS.get(col, col), options,
                index=options.index(default) if default in options else 0,
            )

    submitted = st.form_submit_button("Predict churn", type="primary")

if submitted:
    row = build_row(config, user_inputs)
    churn_probability = float(model.predict_proba(row)[0, 1])

    st.divider()
    st.subheader("Prediction")
    if churn_probability >= 0.5:
        st.error("This customer is **likely to churn**.")
    else:
        st.success("This customer is **likely to stay**.")

    st.metric("Estimated churn probability", f"{churn_probability:.1%}")
    st.progress(churn_probability)

    with st.expander("How was this calculated?"):
        st.write(
            "The final model (XGBoost) expects 99 input columns. The form asks for "
            f"{len(user_inputs)} of them. All other columns are set to a typical value "
            "from the training data (the median for numbers, the most common category "
            "for text). Below is the exact row that was sent to the model."
        )
        st.dataframe(row.T.rename(columns={0: "value"}), height=300)

st.info(
    "This is a course project. The model separates churners from non-churners only "
    "moderately well (test ROC-AUC about 0.69), so treat the result as a rough estimate."
)
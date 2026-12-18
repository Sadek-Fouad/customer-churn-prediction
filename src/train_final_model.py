"""
Re-create the final model (XGBoost) so it can be used by the Streamlit app.

The .joblib model file is not stored on GitHub, so run this once from the
repository root after placing the dataset in data/raw/:

    python src/train_final_model.py

It uses the same split (80/20, random_state=42), the same preprocessing and the
best hyperparameters saved by notebook 03 in results/metrics/best_model_metrics.json.
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.preprocessing import prepare_training_data, build_preprocessor  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "Telecom_customer churn.csv"
METRICS_PATH = ROOT / "results" / "metrics" / "best_model_metrics.json"
MODEL_PATH = ROOT / "models" / "best_model_xgboost.joblib"
RANDOM_STATE = 42

if not DATA_PATH.exists():
    sys.exit(f"Dataset not found: {DATA_PATH}\nPlace the Kaggle CSV in data/raw/.")
if not METRICS_PATH.exists():
    sys.exit(f"{METRICS_PATH} not found. Run notebook 03 first.")

with open(METRICS_PATH, encoding="utf-8") as f:
    saved = json.load(f)
best_params = {k.replace("classifier__", ""): v for k, v in saved["best_params"].items()}
print("Best parameters from notebook 03:", best_params)

df = pd.read_csv(DATA_PATH)
X, y = prepare_training_data(df)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

pipeline = Pipeline([
    ("preprocessor", build_preprocessor(X_train)),
    ("classifier", XGBClassifier(
        tree_method="hist", eval_metric="logloss",
        subsample=0.8, colsample_bytree=0.8,
        n_jobs=6, random_state=RANDOM_STATE, **best_params
    )),
])
pipeline.fit(X_train, y_train)

auc = roc_auc_score(y_test, pipeline.predict_proba(X_test)[:, 1])
print(f"Test ROC-AUC: {auc:.4f}  (notebook 03 reported {saved['test_metrics']['ROC-AUC']:.4f})")

MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(pipeline, MODEL_PATH)
print("Saved:", MODEL_PATH)
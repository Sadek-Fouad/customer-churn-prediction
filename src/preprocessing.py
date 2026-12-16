"""
Reusable preprocessing code for the Telecom Customer Churn project.

This file contains the same steps as notebooks/02_Data_Preprocessing.ipynb,
so the model-training notebook can use them without copying the code.

Expected input:
- A pandas DataFrame with the original customer columns.
- The target column is named "churn".
- The identifier column is named "Customer_ID".

Note: exact duplicate rows were checked in the preprocessing notebook.
This file does not remove duplicates.

Important: fit the preprocessor on the TRAINING data only.

Example:
    from src.preprocessing import prepare_training_data, build_preprocessor
    from sklearn.model_selection import train_test_split

    X, y = prepare_training_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    X_train_processed = preprocessor.fit_transform(X_train)   # fit on train only
    X_test_processed = preprocessor.transform(X_test)         # only transform
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "churn"
ID_COLUMN = "Customer_ID"
AVG6_COLUMNS = ["avg6qty", "avg6rev", "avg6mou"]


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Return the model input features (X).

    - Removes Customer_ID (it only identifies a customer).
    - Removes churn (it is the target, not an input).
    - Adds avg6_missing: 1 if any of avg6qty, avg6rev, avg6mou is missing,
      otherwise 0. It only uses the values of each row itself, so it
      does not cause data leakage.
    """
    X = data.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore").copy()

    available_columns = [c for c in AVG6_COLUMNS if c in X.columns]

    if available_columns:
        X["avg6_missing"] = X[available_columns].isna().any(axis=1).astype(int)

    return X


def prepare_training_data(data: pd.DataFrame):
    """
    Split the original DataFrame into X (features) and y (target).
    """
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"The dataset must contain the column '{TARGET_COLUMN}'.")

    if data[TARGET_COLUMN].isna().any():
        raise ValueError("The target column contains missing values.")

    X = prepare_features(data)
    y = data[TARGET_COLUMN].copy()

    return X, y


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """
    Build the preprocessing object (not fitted yet).

    Numerical columns:   median imputation -> StandardScaler
    Categorical columns: fill missing with "Missing" -> One-Hot Encoding

    Fit it on X_train only.
    """
    numeric_features = X_train.select_dtypes(include=["number"]).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Newer scikit-learn uses sparse_output; older versions use sparse.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", encoder)
    ])

    transformers = []

    if numeric_features:
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        transformers.append(("cat", categorical_pipeline, categorical_features))

    if not transformers:
        raise ValueError("No numerical or categorical input features were found.")

    return ColumnTransformer(transformers=transformers, remainder="drop")

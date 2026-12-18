# Customer Churn Prediction

## Project Overview
A Machine Learning classification project that predicts whether a telecommunications customer will churn (leave) or stay. The project covers exploratory data analysis, preprocessing, model training with hyperparameter tuning, model comparison, and a Streamlit app that predicts churn for a single customer.

## Dataset
- Source: [Telecom Customer Dataset - Kaggle](https://www.kaggle.com/datasets/abhinav89/telecom-customer)
- Records: 100,000
- Columns: 100 (including the identifier `Customer_ID` and the target `churn`)
- Target: `churn` (0 = customer stayed, 1 = customer churned)
- Classes are almost balanced (50.4% stay / 49.6% churn), so no resampling was used.

## Project Workflow
Run the notebooks in this order from the repository root:

1. `notebooks/01_EDA_and_Data_Understanding.ipynb`: structure, missing values, skewness, outliers, churn patterns.
2. `notebooks/02_Data_Preprocessing.ipynb`: duplicates check, `avg6_missing` flag, stratified 80/20 split, preprocessing pipeline.
3. `notebooks/03_Model_Training_and_Evaluation.ipynb`: model training, GridSearchCV tuning, evaluation, comparison, final model.
4. `app/app.py`: Streamlit app for single-customer predictions (see "Running the App").

The reusable preprocessing code is in `src/preprocessing.py` and is shared by all models.

### Key methodology decisions
- **Split:** stratified 80% train / 20% test, `random_state=42`. The test set is used only for the final evaluation.
- **Preprocessing:** median imputation + StandardScaler (numeric); `"Missing"` category + One-Hot Encoding (categorical); `avg6_missing` indicator; outliers kept (no clearly erroneous values).
- **No data leakage:** the preprocessor is inside every scikit-learn `Pipeline`, so it is re-fitted on each training fold during `GridSearchCV`.
- **Tuning:** `GridSearchCV` with 5-fold `StratifiedKFold`; best parameters chosen by ROC-AUC.

## Models
1. Logistic Regression
2. Gaussian Naive Bayes
3. Decision Tree (Gini and Entropy compared)
4. Random Forest
5. XGBoost (bonus)

Softmax is not implemented separately: for a binary target it is equivalent to Logistic Regression.

### Hyperparameters tuned with GridSearchCV

| Model | Parameter grid | Best parameters |
|---|---|---|
| Gaussian Naive Bayes | `var_smoothing`: 1e-9 to 1e-1 (9 values) | `var_smoothing=0.01` |
| Logistic Regression | `C`: 0.001, 0.01, 0.1, 1, 10 | `C=0.1` |
| Decision Tree (Gini / Entropy) | `max_depth`: 5, 10, 20; `min_samples_leaf`: 5, 20, 50 | `max_depth=10`, `min_samples_leaf=50` (both criteria) |
| Random Forest | `max_depth`: 10, 20, None; `min_samples_leaf`: 1, 5, 20; `max_features`: sqrt, log2; 200 trees | `max_depth=20`, `min_samples_leaf=5`, `max_features=sqrt` |
| XGBoost | `max_depth`: 3, 5, 7; `learning_rate`: 0.05, 0.1; `n_estimators`: 200, 400; `subsample=0.8` and `colsample_bytree=0.8` fixed | `max_depth=7`, `learning_rate=0.05`, `n_estimators=400` |

## Evaluation Metrics
Accuracy, Precision, Recall, F1-score, ROC-AUC.

## Results (test set, 20,000 customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | 0.6378 | 0.6322 | 0.6433 | 0.6377 | **0.6945** | 0.6957 |
| Random Forest | 0.6269 | 0.6199 | 0.6388 | 0.6292 | 0.6759 | 0.6765 |
| Decision Tree (gini) | 0.5977 | 0.5910 | 0.6114 | 0.6010 | 0.6394 | 0.6393 |
| Decision Tree (entropy) | 0.5968 | 0.5909 | 0.6062 | 0.5985 | 0.6380 | 0.6406 |
| Logistic Regression | 0.5976 | 0.5938 | 0.5954 | 0.5946 | 0.6328 | 0.6298 |
| Gaussian Naive Bayes | 0.5317 | 0.5168 | 0.8484 | 0.6423 | 0.5829 | 0.5804 |

**Selected model: XGBoost** (`learning_rate=0.05`, `max_depth=7`, `n_estimators=400`, `subsample=0.8`, `colsample_bytree=0.8`). It has the best ROC-AUC, accuracy, precision, recall and F1 among the models that rank customers well, and its cross-validation and test scores agree.

Notes:
- Gaussian Naive Bayes has the highest F1 only because it predicts "churn" for most customers (high recall, low precision); its ROC-AUC is the lowest.
- Gini and Entropy give practically the same results for the Decision Tree.
- The tree-based models fit the training data more closely than the validation data (XGBoost train ROC-AUC 0.901 vs 0.696). The test scores are reliable, but churn is only moderately predictable from these features.
- The Random Forest's feature importance shows that handset age (`eqpdays`), account age (`months`) and usage/revenue measures are the most used features. Importance shows what the model uses, not what causes churn.

Saved outputs: figures in `results/figures/`, metrics in `results/metrics/`.

## Installation
Tested with Python 3.12.

```bash
git clone https://github.com/Sadek-Fouad/customer-churn-prediction.git
cd customer-churn-prediction
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Dataset Setup
Download the dataset from the Kaggle source above and place the CSV at:

`data/raw/Telecom_customer churn.csv`

The raw data is not committed to GitHub.

## Running the App

The Streamlit app lets you enter customer details and shows the predicted churn probability from the final XGBoost model. The form asks for 12 fields (8 numeric and 4 categorical); all other model inputs are filled with typical values from the training data (the median for numbers, the most common category for text).

The saved model file is not stored on GitHub. After placing the dataset in `data/raw/`, create it once from the repository root (this trains a single model with the best parameters found in notebook 03, so it is much faster than the grid search):

```bash
python src/train_final_model.py
```

Then start the app:

```bash
python -m streamlit run app/app.py
```

Do not use "Run Python File" in VS Code; Streamlit apps must be started with the command above.

The app also needs `results/metrics/app_config.json` (slider ranges and default values), which is included in the repository and was created by notebook 03.

## Repository Structure
- `notebooks/`: the three main project notebooks.
- `src/`: reusable Python code (`preprocessing.py`, and `train_final_model.py` to recreate the final model).
- `data/`: dataset storage (`raw/` is local only).
- `models/`: saved final model (created by `src/train_final_model.py` or notebook 03; not stored on GitHub).
- `results/`: evaluation figures (`figures/`) and metrics (`metrics/`).
- `app/`: Streamlit application (`app.py`).
- `reports/`: project report.

Machine Learning course project.
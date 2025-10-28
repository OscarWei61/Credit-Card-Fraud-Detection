# Credit Card Fraud Detection — GBDT / XGBoost Experiment Summary

This repository uses the Kaggle Credit Card Fraud dataset (source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data) for experiments. The main experiments are implemented in the Jupyter notebook `gbdt_creditcard_notebook.ipynb`. The notebook includes a baseline GBDT model, XGBoost experiments with cross-validation, model-based feature selection, and a final soft-voting ensemble combining XGBoost, LightGBM, and CatBoost.

The README below documents the dataset, experimental setup, key results taken from the notebook outputs, reproduction steps, and suggested next steps.

## Dataset

- Source: Kaggle — Credit Card Fraud (anonymized features, time, and amount)
- Total samples: 56,962
- Positive (fraud) samples: 98 (≈ 0.17%)
- Negative-to-positive ratio: ≈ 577 : 1 (highly imbalanced)

## Experiment setup (important choices)

- Split: train / validation = 0.8 / 0.2 (train_test_split(..., random_state=42))
- Baseline: sklearn `GradientBoostingClassifier` used as a reference baseline
- Advanced model: `XGBClassifier` with example hyperparameters: n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8. `scale_pos_weight` is used to counter class imbalance.
- Cross-validation: RepeatedStratifiedKFold (n_splits=5, n_repeats=3, random_state=42), scoring by ROC AUC
- Feature selection: `SelectFromModel` using a fitted XGBoost model with threshold='median' (keep features with importance above the median)
- Final ensemble: soft-voting `VotingClassifier` (XGBoost + LightGBM + CatBoost) trained on the selected features

## Key results (summary)

The following values were taken from the notebook outputs.

- Baseline (GradientBoostingClassifier)
  - ROC AUC: 0.7855
  - Precision (positive class): 0.74
  - Recall (positive class): 0.60
  - F1 (positive class): 0.66

- Improved model (XGBoost + RepeatedStratifiedKFold + Feature Selection)
  - Mean ROC AUC (5×3 CV): 0.9783 ± 0.0058
  - Selected features: 15 / 30 (SelectFromModel with threshold='median')
  - Precision (positive class): 0.52
  - Recall (positive class): 0.90
  - F1 (positive class): 0.66

Interpretation

- By using class-weighting (scale_pos_weight) and repeated stratified cross-validation, the XGBoost workflow achieved strong discriminative performance (AUC ≈ 0.98).
- Recall increased from 0.60 (baseline) to 0.90, indicating the model now detects most fraud cases — often a desirable outcome in risk-sensitive applications.
- Precision decreased from 0.74 to 0.52, a common trade-off when optimizing for higher recall (more true positives detected at the cost of more false positives).
- Model-based feature selection reduced input dimensions from 30 to approximately 15, improving interpretability and stability while maintaining high AUC.

## How to reproduce

Quick reproduction steps for Windows PowerShell:

```powershell
pip install -r requirements.txt
```

1. Place `creditcard.csv` in the repository root (same folder as the notebook).
2. Launch Jupyter and run `gbdt_creditcard_notebook.ipynb`, executing cells in order:

```powershell
jupyter notebook gbdt_creditcard_notebook.ipynb
```

Notes: to reproduce exact outputs, use the same random seed (random_state=42 in the notebook) and the same CV configuration (RepeatedStratifiedKFold 5×3).

## Files in this repository

- `gbdt_creditcard_notebook.ipynb` — Jupyter notebook with data loading, baseline model, XGBoost CV, SelectFromModel feature selection and ensemble experiments
- `requirements.txt` — Python dependencies to run the notebook
- `creditcard.csv` — Original data from Kaggle (please download and place in the repository root)
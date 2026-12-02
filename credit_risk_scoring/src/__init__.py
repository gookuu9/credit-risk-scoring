"""Credit Risk Scoring Package (CSE 2793 - Project 2, Group 3).

Modules:
    data_loader: Official UCI Statlog (German Credit Data, ID=144) ingestion and decoding.
    eda_analysis: Data quality audit, descriptive statistics, hypothesis tests, and EDA plots.
    preprocessing_fe: Leak-free train/test split, domain feature engineering, Winsorization,
        hybrid encoding/scaling, VIF diagnostics, and RFECV feature selection.
    model_training: Baselines and candidate classifiers with Stratified 5-Fold RandomizedSearchCV.
    evaluation_xai: Test evaluation, UCI 5:1 cost threshold optimization, SHAP, and fairness audit.
"""

__all__ = [
    "data_loader",
    "eda_analysis",
    "preprocessing_fe",
    "model_training",
    "evaluation_xai",
]

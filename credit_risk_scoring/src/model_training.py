"""Model Training, Imbalance Handling, and Stratified 5-Fold Hyperparameter Tuning.

Trains and tunes 2 Baseline Models and 4 Candidate Models:
    1. Logistic Regression (Baseline, class_weight='balanced')
    2. Decision Tree (Baseline, class_weight='balanced')
    3. Random Forest (class_weight='balanced_subsample')
    4. XGBoost (Cost-Weighted, scale_pos_weight = N_good / N_bad)
    5. LightGBM (SMOTE inside imblearn Pipeline)
    6. Multi-Layer Perceptron (MLP with early_stopping + inside-fold SMOTE)

Exports:
    - outputs/tables/06_best_hyperparameters.csv
    - outputs/models/best_credit_risk_model.joblib
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .preprocessing_fe import RANDOM_STATE, build_preprocessor_steps


@dataclass
class TrainingArtifacts:
    """Container for tuned pipelines, CV summary table, and champion selection."""

    tuned_models: Dict[str, Any]
    cv_summary_df: pd.DataFrame
    percentage_table_df: pd.DataFrame
    champion_name: str
    champion_pipeline: Any


def _build_model_specs(scale_pos_weight: float) -> List[Dict[str, Any]]:
    """Define baseline and candidate pipelines along with hyperparameter search spaces."""
    specs = [
        {
            "name": "Logistic Regression (Baseline)",
            "category": "Baseline",
            "imbalance_strategy": "class_weight='balanced'",
            "pipeline": Pipeline(
                steps=build_preprocessor_steps()
                + [
                    (
                        "clf",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=2000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__C": [0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0],
                "clf__solver": ["lbfgs", "liblinear"],
            },
        },
        {
            "name": "Decision Tree (Baseline)",
            "category": "Baseline",
            "imbalance_strategy": "class_weight='balanced'",
            "pipeline": Pipeline(
                steps=build_preprocessor_steps()
                + [
                    (
                        "clf",
                        DecisionTreeClassifier(
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__max_depth": [3, 4, 5, 6, 8, None],
                "clf__min_samples_split": [2, 5, 10, 20],
                "clf__min_samples_leaf": [1, 3, 5, 10],
                "clf__criterion": ["gini", "entropy"],
            },
        },
        {
            "name": "Random Forest",
            "category": "Candidate",
            "imbalance_strategy": "class_weight='balanced_subsample'",
            "pipeline": Pipeline(
                steps=build_preprocessor_steps()
                + [
                    (
                        "clf",
                        RandomForestClassifier(
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__n_estimators": [150, 250, 350],
                "clf__max_depth": [5, 7, 9, 12, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2", 0.5],
            },
        },
        {
            "name": "XGBoost (Cost-Weighted)",
            "category": "Candidate",
            "imbalance_strategy": f"scale_pos_weight={scale_pos_weight:.3f}",
            "pipeline": Pipeline(
                steps=build_preprocessor_steps()
                + [
                    (
                        "clf",
                        XGBClassifier(
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "clf__n_estimators": [120, 200, 300],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.70, 0.85, 1.0],
                "clf__reg_lambda": [1.0, 2.0, 5.0],
            },
        },
        {
            "name": "LightGBM (SMOTE Pipeline)",
            "category": "Candidate",
            "imbalance_strategy": "SMOTE (inside CV fold)",
            "pipeline": ImbPipeline(
                steps=build_preprocessor_steps()
                + [
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "clf",
                        LGBMClassifier(
                            random_state=RANDOM_STATE,
                            verbose=-1,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "smote__k_neighbors": [3, 5, 7],
                "clf__n_estimators": [120, 200, 300],
                "clf__max_depth": [3, 4, 5, -1],
                "clf__num_leaves": [15, 23, 31],
                "clf__learning_rate": [0.03, 0.05, 0.08, 0.12],
                "clf__subsample": [0.75, 0.85, 1.0],
                "clf__colsample_bytree": [0.70, 0.85, 1.0],
            },
        },
        {
            "name": "Multi-Layer Perceptron (MLP)",
            "category": "Candidate",
            "imbalance_strategy": "SMOTE (inside CV fold) + early_stopping",
            "pipeline": ImbPipeline(
                steps=build_preprocessor_steps()
                + [
                    ("smote", SMOTE(random_state=RANDOM_STATE)),
                    (
                        "clf",
                        MLPClassifier(
                            early_stopping=True,
                            validation_fraction=0.15,
                            n_iter_no_change=15,
                            max_iter=500,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "param_distributions": {
                "smote__k_neighbors": [3, 5],
                "clf__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
                "clf__alpha": [0.0005, 0.001, 0.01, 0.05],
                "clf__learning_rate_init": [0.0005, 0.001, 0.005],
                "clf__activation": ["relu", "tanh"],
            },
        },
    ]
    return specs


def train_and_tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tables_dir: Path,
    models_dir: Path,
    X_test: pd.DataFrame | None = None,
    y_test: pd.Series | None = None,
    verbose: bool = True,
) -> TrainingArtifacts:
    """Tune all 6 models via Stratified 5-Fold RandomizedSearchCV and save champion.

    Note:
        X_test and y_test (when provided) are used strictly for post-fit progress
        printing; hyperparameter search and champion selection use X_train CV only.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    n_good = int((y_train == 0).sum())
    n_bad = int((y_train == 1).sum())
    scale_pos_weight = n_good / max(n_bad, 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    specs = _build_model_specs(scale_pos_weight)

    tuned_models: Dict[str, Any] = {}
    records: List[Dict[str, Any]] = []
    pct_rows: List[Dict[str, Any]] = []
    total_models = len(specs)

    for idx, spec in enumerate(specs, start=1):
        name = spec["name"]
        if verbose:
            print(f"[{idx}/{total_models}] Training {name}...")

        t0 = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=spec["pipeline"],
            param_distributions=spec["param_distributions"],
            n_iter=12,
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            refit=True,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        best_est = search.best_estimator_
        tuned_models[name] = best_est

        # Compute full 5-fold CV diagnostics strictly on the training set
        cv_scores = cross_validate(
            best_est,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "average_precision", "f1", "recall"],
            n_jobs=-1,
        )

        clean_params = {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in search.best_params_.items()
        }

        train_acc = float(accuracy_score(y_train, best_est.predict(X_train)))
        roc_mean = float(np.mean(cv_scores["test_roc_auc"]))
        roc_std = float(np.std(cv_scores["test_roc_auc"], ddof=1))
        pr_mean = float(np.mean(cv_scores["test_average_precision"]))
        f1_mean = float(np.mean(cv_scores["test_f1"]))
        rec_mean = float(np.mean(cv_scores["test_recall"]))

        if X_test is not None and y_test is not None:
            test_probs = best_est.predict_proba(X_test)[:, 1]
            test_preds = (test_probs >= 0.50).astype(int)
            test_acc = float(accuracy_score(y_test, test_preds))
            test_prec = float(precision_score(y_test, test_preds, zero_division=0))
            test_rec = float(recall_score(y_test, test_preds, zero_division=0))
            test_f1 = float(f1_score(y_test, test_preds, zero_division=0))
            test_auc = float(roc_auc_score(y_test, test_probs))
        else:
            test_acc = test_prec = test_rec = test_f1 = test_auc = 0.0

        if verbose:
            if X_test is not None and y_test is not None:
                print(
                    f"      -> Train Accuracy: {train_acc * 100:.2f}% | "
                    f"5-Fold CV Score: {roc_mean * 100:.2f}% | "
                    f"Test Accuracy: {test_acc * 100:.2f}% | "
                    f"ROC-AUC: {test_auc * 100:.2f}% | "
                    f"Default Recall: {test_rec * 100:.2f}%"
                )
            else:
                print(
                    f"      -> Train Accuracy: {train_acc * 100:.2f}% | "
                    f"5-Fold CV Score: {roc_mean * 100:.2f}% | Time: {elapsed:.2f}s"
                )

        pct_rows.append(
            {
                "Model Name": name,
                "Train Acc (%)": round(train_acc * 100.0, 2),
                "CV Score (%)": round(roc_mean * 100.0, 2),
                "Test Acc (%)": round(test_acc * 100.0, 2),
                "Precision (%)": round(test_prec * 100.0, 2),
                "Recall (%)": round(test_rec * 100.0, 2),
                "F1-Score (%)": round(test_f1 * 100.0, 2),
                "ROC-AUC (%)": round(test_auc * 100.0, 2),
            }
        )

        records.append(
            {
                "Model": name,
                "Category": spec["category"],
                "Imbalance_Strategy": spec["imbalance_strategy"],
                "CV_Mean_ROC_AUC": round(roc_mean, 4),
                "CV_Std_ROC_AUC": round(roc_std, 4),
                "CV_Mean_PR_AUC": round(pr_mean, 4),
                "CV_Mean_F1": round(f1_mean, 4),
                "CV_Mean_Recall": round(rec_mean, 4),
                "Search_Time_Sec": round(elapsed, 2),
                "Best_Hyperparameters": json.dumps(clean_params, sort_keys=True),
            }
        )

    cv_summary_df = (
        pd.DataFrame(records)
        .sort_values("CV_Mean_ROC_AUC", ascending=False)
        .reset_index(drop=True)
    )
    pct_table_df = (
        pd.DataFrame(pct_rows)
        .sort_values("CV Score (%)", ascending=False)
        .reset_index(drop=True)
    )
    out_csv = tables_dir / "06_best_hyperparameters.csv"
    cv_summary_df.to_csv(out_csv, index=False)

    champion_name = str(cv_summary_df.loc[0, "Model"])
    champion_pipeline = tuned_models[champion_name]
    champion_path = models_dir / "best_credit_risk_model.joblib"
    joblib.dump(champion_pipeline, champion_path)

    return TrainingArtifacts(
        tuned_models=tuned_models,
        cv_summary_df=cv_summary_df,
        percentage_table_df=pct_table_df,
        champion_name=champion_name,
        champion_pipeline=champion_pipeline,
    )

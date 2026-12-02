"""Leak-Free Preprocessing, Domain Feature Engineering, Winsorization, and Feature Selection.

Implements:
    - Stratified 80/20 train-test split BEFORE any statistical fitting.
    - DomainFeatureEngineer: 6 financial & stability ratio features.
    - IQRWinsorizer: training-fitted 1.5*IQR capping for skewed continuous features.
    - Hybrid ColumnTransformer: RobustScaler + OrdinalEncoder + OneHotEncoder.
    - Multicollinearity (VIF) diagnostics and Mutual Information + 5-fold RFECV ranking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .data_loader import FEATURE_COLUMNS, NUMERICAL_FEATURES, TARGET_COLUMN

RANDOM_STATE: int = 42

ENGINEERED_FEATURES: List[str] = [
    "monthly_installment_est",
    "credit_to_age_ratio",
    "liquidity_tier_score",
    "financial_burden_index",
    "employment_to_age_ratio",
    "credit_density",
]

ALL_NUMERICAL_FEATURES: List[str] = NUMERICAL_FEATURES + ENGINEERED_FEATURES

WINSORIZE_COLUMNS: List[str] = [
    "credit_amount",
    "duration_months",
    "monthly_installment_est",
    "financial_burden_index",
]

ORDINAL_CATEGORIES: Dict[str, List[str]] = {
    "checking_status": [
        "< 0 DM",
        "0 to < 200 DM",
        ">= 200 DM / Salary",
        "No Checking Account",
    ],
    "savings_status": [
        "< 100 DM",
        "100 to < 500 DM",
        "500 to < 1000 DM",
        ">= 1000 DM",
        "Unknown / No Savings Account",
    ],
    "employment_since": [
        "Unemployed",
        "< 1 Year",
        "1 to < 4 Years",
        "4 to < 7 Years",
        ">= 7 Years",
    ],
    "job_qualification": [
        "Unemployed / Unskilled Non-Res",
        "Unskilled Resident",
        "Skilled Employee / Official",
        "Management / Self-Employed",
    ],
}

ORDINAL_FEATURES: List[str] = list(ORDINAL_CATEGORIES.keys())

NOMINAL_FEATURES: List[str] = [
    "credit_history",
    "purpose",
    "personal_status_sex",
    "other_debtors_guarantors",
    "property_type",
    "other_installment_plans",
    "housing_type",
    "telephone",
    "foreign_worker",
]

CHECKING_LIQUIDITY_MAP: Dict[str, float] = {
    "< 0 DM": 0.0,
    "0 to < 200 DM": 1.0,
    ">= 200 DM / Salary": 2.0,
    "No Checking Account": 3.0,
}

SAVINGS_LIQUIDITY_MAP: Dict[str, float] = {
    "< 100 DM": 0.0,
    "100 to < 500 DM": 1.0,
    "500 to < 1000 DM": 2.0,
    ">= 1000 DM": 3.0,
    "Unknown / No Savings Account": 4.0,
}

EMPLOYMENT_TENURE_YEARS: Dict[str, float] = {
    "Unemployed": 0.0,
    "< 1 Year": 0.5,
    "1 to < 4 Years": 2.5,
    "4 to < 7 Years": 5.5,
    ">= 7 Years": 8.5,
}


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineer 6 credit-domain financial and borrower stability indicators."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DomainFeatureEngineer":
        """Stateless deterministic feature engineering fit."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create 6 domain features without mutating the input DataFrame."""
        df = X.copy()
        duration_safe = np.maximum(df["duration_months"].astype(float), 1.0)
        age_safe = np.maximum(df["age_years"].astype(float), 1.0)

        df["monthly_installment_est"] = df["credit_amount"].astype(float) / duration_safe
        df["credit_to_age_ratio"] = df["credit_amount"].astype(float) / age_safe

        checking_score = df["checking_status"].map(CHECKING_LIQUIDITY_MAP).fillna(1.5)
        savings_score = df["savings_status"].map(SAVINGS_LIQUIDITY_MAP).fillna(1.5)
        df["liquidity_tier_score"] = checking_score + savings_score

        df["financial_burden_index"] = (
            df["monthly_installment_est"] * df["installment_rate_pct"].astype(float)
        )

        emp_years = df["employment_since"].map(EMPLOYMENT_TENURE_YEARS).fillna(2.5)
        df["employment_to_age_ratio"] = emp_years / age_safe

        df["credit_density"] = (
            df["existing_credits_count"].astype(float)
            / (df["residence_since_years"].astype(float) + 1.0)
        )
        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output column names preserving scikit-learn pipeline compatibility."""
        base = list(input_features) if input_features is not None else FEATURE_COLUMNS
        return np.asarray(base + ENGINEERED_FEATURES, dtype=object)


class IQRWinsorizer(BaseEstimator, TransformerMixin):
    """Training-fitted 1.5 * IQR Winsorizer for heavy-tailed continuous features."""

    def __init__(
        self,
        columns: Optional[List[str]] = None,
        iqr_multiplier: float = 1.5,
    ) -> None:
        self.columns = columns if columns is not None else list(WINSORIZE_COLUMNS)
        self.iqr_multiplier = iqr_multiplier

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "IQRWinsorizer":
        """Learn lower and upper IQR fence bounds strictly from training data."""
        self.bounds_: Dict[str, Tuple[float, float]] = {}
        for col in self.columns:
            vals = X[col].astype(float)
            q25 = float(vals.quantile(0.25))
            q75 = float(vals.quantile(0.75))
            iqr = q75 - q25
            lower = q25 - self.iqr_multiplier * iqr
            upper = q75 + self.iqr_multiplier * iqr
            self.bounds_[col] = (lower, upper)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clip specified continuous columns to training-learned bounds."""
        df = X.copy()
        for col, (lower, upper) in self.bounds_.items():
            df[col] = np.clip(df[col].astype(float), lower, upper)
        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return unchanged feature names."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(FEATURE_COLUMNS + ENGINEERED_FEATURES, dtype=object)


def build_preprocessor_steps() -> List[Tuple[str, BaseEstimator]]:
    """Return fresh, unfitted feature engineering & column transformation steps."""
    ordinal_categories = [ORDINAL_CATEGORIES[col] for col in ORDINAL_FEATURES]

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), ALL_NUMERICAL_FEATURES),
            (
                "ord",
                OrdinalEncoder(
                    categories=ordinal_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_FEATURES,
            ),
            (
                "nom",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
                NOMINAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return [
        ("feature_engineer", DomainFeatureEngineer()),
        ("winsorizer", IQRWinsorizer(columns=WINSORIZE_COLUMNS, iqr_multiplier=1.5)),
        ("column_transformer", column_transformer),
    ]


def build_preprocessor() -> Pipeline:
    """Construct the complete leak-free feature engineering & transformation pipeline."""
    return Pipeline(steps=build_preprocessor_steps())


@dataclass
class PreparedData:
    """Container holding leak-free split, fitted preprocessor, and selection outputs."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    preprocessor: Pipeline
    X_train_processed: pd.DataFrame
    X_test_processed: pd.DataFrame
    feature_names: List[str]
    vif_df: pd.DataFrame
    selection_df: pd.DataFrame


def _compute_vif_table(
    X_train_proc: pd.DataFrame, tables_dir: Path, verbose: bool = False
) -> pd.DataFrame:
    """Compute Variance Inflation Factor across scaled numerical features (train only)."""
    num_df = X_train_proc[ALL_NUMERICAL_FEATURES].astype(float).copy()
    num_vals = num_df.to_numpy()
    # Include intercept column for accurate VIF estimation via statsmodels
    design_matrix = np.column_stack([np.ones(len(num_vals)), num_vals])

    rows = []
    for idx, col in enumerate(ALL_NUMERICAL_FEATURES):
        vif_val = float(variance_inflation_factor(design_matrix, idx + 1))
        rows.append(
            {
                "Feature": col,
                "Feature_Source": "Raw" if col in NUMERICAL_FEATURES else "Engineered",
                "VIF": round(vif_val, 3),
                "Collinearity_Band": (
                    "Low (<5)"
                    if vif_val < 5.0
                    else ("Moderate (5-10)" if vif_val < 10.0 else "High (>=10)")
                ),
            }
        )

    vif_df = pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    out_path = tables_dir / "04_vif_multicollinearity.csv"
    vif_df.to_csv(out_path, index=False)
    if verbose:
        print(f"Saved VIF multicollinearity diagnostics: {out_path}")
    return vif_df


def _run_feature_selection(
    X_train_proc: pd.DataFrame,
    y_train: pd.Series,
    tables_dir: Path,
    figures_dir: Path,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, int, float]:
    """Rank features using Mutual Information and 5-fold RFECV (train only)."""
    mi_scores = mutual_info_classif(
        X_train_proc.to_numpy(),
        y_train.to_numpy(),
        random_state=RANDOM_STATE,
    )

    base_lr = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rfecv = RFECV(
        estimator=base_lr,
        step=1,
        cv=cv,
        scoring="roc_auc",
        min_features_to_select=10,
        n_jobs=-1,
    )
    rfecv.fit(X_train_proc.to_numpy(), y_train.to_numpy())

    fitted_lr = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=RANDOM_STATE,
    ).fit(X_train_proc.to_numpy(), y_train.to_numpy())
    abs_coef = np.abs(fitted_lr.coef_[0])

    selection_df = pd.DataFrame(
        {
            "Feature": X_train_proc.columns,
            "Mutual_Info_Score": np.round(mi_scores, 5),
            "RFECV_Ranking": rfecv.ranking_,
            "RFECV_Selected": rfecv.support_,
            "Abs_LogReg_Coef": np.round(abs_coef, 5),
        }
    )
    # Composite normalized rank score for balanced visualization
    mi_norm = selection_df["Mutual_Info_Score"] / max(selection_df["Mutual_Info_Score"].max(), 1e-9)
    coef_norm = selection_df["Abs_LogReg_Coef"] / max(selection_df["Abs_LogReg_Coef"].max(), 1e-9)
    selection_df["Composite_Importance"] = np.round(0.5 * mi_norm + 0.5 * coef_norm, 5)
    selection_df = selection_df.sort_values(
        ["RFECV_Ranking", "Composite_Importance"],
        ascending=[True, False],
    ).reset_index(drop=True)

    out_path = tables_dir / "05_feature_selection_ranking.csv"
    selection_df.to_csv(out_path, index=False)

    # Plot top 15 predictors (fig06)
    top15 = selection_df.sort_values("Composite_Importance", ascending=False).head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    colors_mi = ["#1B7F79" if sel else "#7B8D93" for sel in top15["RFECV_Selected"]]
    axes[0].barh(top15["Feature"], top15["Mutual_Info_Score"], color=colors_mi, edgecolor="#222222")
    axes[0].set_title("Top 15 Features by Mutual Information (Train Fold)")
    axes[0].set_xlabel("Mutual Information Score")
    axes[0].tick_params(axis="y", labelsize=8.8)

    axes[1].barh(top15["Feature"], top15["Abs_LogReg_Coef"], color="#2B5B84", edgecolor="#222222")
    axes[1].set_title(f"Top 15 Standardized |LogReg Coef| (RFECV Optimal={rfecv.n_features_})")
    axes[1].set_xlabel("Absolute Logistic Regression Coefficient")
    axes[1].tick_params(axis="y", labelsize=8.8)

    fig.suptitle(
        "Figure 6: Leak-Free Feature Selection Scores (Mutual Information & 5-Fold RFECV)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig06_feature_selection_scores.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    rfecv_best_auc = float(max(rfecv.cv_results_["mean_test_score"]))
    if verbose:
        print(
            f"Feature Selection: RFECV selected {rfecv.n_features_}/"
            f"{X_train_proc.shape[1]} features (CV ROC-AUC={rfecv_best_auc:.2%})"
        )
    return selection_df, int(rfecv.n_features_), rfecv_best_auc


def prepare_and_audit_features(
    df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
    verbose: bool = False,
) -> PreparedData:
    """Perform stratified 80/20 split, fit preprocessing on train only, and audit features."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Strict leak-free stratified split BEFORE fitting any scaler, encoder, or Winsorizer
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor()
    X_train_arr = preprocessor.fit_transform(X_train, y_train)
    X_test_arr = preprocessor.transform(X_test)

    ct = preprocessor.named_steps["column_transformer"]
    feature_names = list(ct.get_feature_names_out())

    X_train_proc = pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index)
    X_test_proc = pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index)

    if verbose:
        winsor_bounds = preprocessor.named_steps["winsorizer"].bounds_
        print(
            f"Split -> Train: {len(X_train)} | Test: {len(X_test)} | "
            f"Features: {X_train_proc.shape[1]}"
        )
        for col, (lo, hi) in winsor_bounds.items():
            print(f"  Winsorizer {col}: [{lo:.2f}, {hi:.2f}]")

    vif_df = _compute_vif_table(X_train_proc, tables_dir, verbose=verbose)
    selection_df, _, _ = _run_feature_selection(
        X_train_proc, y_train, tables_dir, figures_dir, verbose=verbose
    )

    return PreparedData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        preprocessor=preprocessor,
        X_train_processed=X_train_proc,
        X_test_processed=X_test_proc,
        feature_names=feature_names,
        vif_df=vif_df,
        selection_df=selection_df,
    )

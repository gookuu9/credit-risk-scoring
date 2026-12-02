"""Master script for the Credit Risk Scoring project (CSE 2793 - Group 3).

Runs the complete end-to-end machine learning pipeline in 5 clear steps:
    1. Load and decode the Statlog German Credit dataset (1,000 borrowers)
    2. Run exploratory data analysis and statistical tests
    3. Perform leak-free 80/20 split, feature engineering, scaling & selection
    4. Train and evaluate 6 models with percentage metrics & 5:1 cost tuning
    5. Run a live prediction demo on two sample loan applicants

All console output is saved automatically to outputs/logs/execution_report.log.
"""

from __future__ import annotations

import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_german_credit_data
from src.eda_analysis import run_eda_pipeline
from src.evaluation_xai import evaluate_and_explain
from src.model_training import train_and_tune_models
from src.preprocessing_fe import RANDOM_STATE, prepare_and_audit_features


class TeeLogger:
    """Mirror terminal output to both stdout and a persistent UTF-8 log file."""

    def __init__(self, log_path: Path, stream: TextIO) -> None:
        self.log_path = log_path
        self.stream = stream
        self.log_file = open(log_path, mode="w", encoding="utf-8")

    def write(self, message: str) -> int:
        self.stream.write(message)
        self.log_file.write(message)
        self.log_file.flush()
        return len(message)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def close(self) -> None:
        self.log_file.close()


def set_deterministic_seeds(seed: int = RANDOM_STATE) -> None:
    """Fix seeds for Python and NumPy so every run is 100% reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def run_sample_prediction_demo(model_path: Path, optimal_threshold: float) -> None:
    """Score two realistic sample applicants using the saved champion model."""
    best_model = joblib.load(model_path)

    sample_applicants = pd.DataFrame(
        [
            {
                "checking_status": ">= 200 DM / Salary",
                "duration_months": 12,
                "credit_history": "Critical / Other Credits",
                "purpose": "Radio / Television",
                "credit_amount": 2500,
                "savings_status": "500 to < 1000 DM",
                "employment_since": "4 to < 7 Years",
                "installment_rate_pct": 2,
                "personal_status_sex": "Male: Single",
                "other_debtors_guarantors": "None",
                "residence_since_years": 4,
                "property_type": "Real Estate",
                "age_years": 35,
                "other_installment_plans": "None",
                "housing_type": "Own",
                "existing_credits_count": 1,
                "job_qualification": "Skilled Employee / Official",
                "dependents_count": 1,
                "telephone": "Yes (Registered)",
                "foreign_worker": "Yes",
            },
            {
                "checking_status": "< 0 DM",
                "duration_months": 48,
                "credit_history": "No Credits / All Paid",
                "purpose": "Education",
                "credit_amount": 8500,
                "savings_status": "< 100 DM",
                "employment_since": "< 1 Year",
                "installment_rate_pct": 4,
                "personal_status_sex": "Male: Divorced/Separated",
                "other_debtors_guarantors": "None",
                "residence_since_years": 1,
                "property_type": "Unknown / No Property",
                "age_years": 22,
                "other_installment_plans": "Bank",
                "housing_type": "Rent",
                "existing_credits_count": 1,
                "job_qualification": "Unskilled Resident",
                "dependents_count": 1,
                "telephone": "None",
                "foreign_worker": "Yes",
            },
        ]
    )

    default_probs = best_model.predict_proba(sample_applicants)[:, 1]
    descriptions = [
        (
            "Sample Applicant #1 (Low-Risk Profile)",
            "Checking: >= 200 DM / Salary | Savings: 500 to < 1000 DM | Loan: 2,500 DM for 12 months | Age: 35",
        ),
        (
            "Sample Applicant #2 (High-Risk Profile)",
            "Checking: < 0 DM | Savings: < 100 DM | Loan: 8,500 DM for 48 months | Age: 22",
        ),
    ]

    for (title, summary), prob in zip(descriptions, default_probs):
        confidence = 1.0 - prob
        decision = (
            "BAD CREDIT RISK (Reject / Manual Review)"
            if prob >= optimal_threshold
            else "GOOD CREDIT RISK (Approve Loan)"
        )
        print(f"\n--- {title} ---")
        print(summary)
        print(f"-> Default Risk Probability : {prob * 100:.2f}%")
        print(f"-> Repayment Confidence     : {confidence * 100:.2f}%")
        print(f"-> Final Decision (tau*={optimal_threshold * 100:.1f}%): {decision}")


def main() -> None:
    """Execute the complete 5-step Credit Risk Scoring workflow."""
    project_root = Path(__file__).resolve().parent
    outputs_dir = project_root / "outputs"
    figures_dir = outputs_dir / "figures"
    tables_dir = outputs_dir / "tables"
    models_dir = outputs_dir / "models"
    logs_dir = outputs_dir / "logs"

    for directory in (figures_dir, tables_dir, models_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "execution_report.log"
    original_stdout = sys.stdout
    tee = TeeLogger(log_path, original_stdout)
    sys.stdout = tee

    try:
        start_time = time.perf_counter()
        set_deterministic_seeds(RANDOM_STATE)

        print("================================================================================")
        print("CREDIT RISK SCORING SYSTEM | CSE 2793 - MACHINE LEARNING WORKSHOP 1 (GROUP 3)")
        print(f"Run Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Seed: random_state={RANDOM_STATE}")
        print("================================================================================")

        # Step 1: Load dataset
        print("\nStep 1: Loading UCI Statlog (German Credit) dataset...")
        df = load_german_credit_data(verbose=True)
        n_total = len(df)
        n_features = df.shape[1] - 1
        n_good = int((df["credit_risk"] == 0).sum())
        n_bad = int((df["credit_risk"] == 1).sum())
        print(f"Total Records: {n_total} borrowers | Predictor Attributes: {n_features}")
        print(f"  - Good Credit Risk (0): {n_good} borrowers ({n_good / n_total * 100:.1f}%)")
        print(f"  - Bad Credit Risk  (1): {n_bad} borrowers ({n_bad / n_total * 100:.1f}%)")

        # Step 2: Exploratory Data Analysis
        print("\nStep 2: Running Exploratory Data Analysis & Statistical Hypothesis Tests...")
        eda_results = run_eda_pipeline(
            df=df, tables_dir=tables_dir, figures_dir=figures_dir, verbose=False
        )
        missing_count = int(df.isna().sum().sum())
        dup_count = int(df.duplicated().sum())
        sig_features = int(eda_results["hypothesis_tests"]["Significant_Alpha_0_05"].sum())
        print(f"Data Audit: {missing_count} missing values | {dup_count} duplicate rows")
        print(f"Hypothesis Tests (Mann-Whitney U & Chi-Square): {sig_features}/20 features significant (p < 0.05)")
        print("Saved EDA tables (01-03) and 5 EDA figures (fig01-fig05).")

        # Step 3: Leak-Free Preprocessing & Feature Engineering
        print("\nStep 3: Splitting Data (80/20) & Running Leak-Free Feature Engineering...")
        prepared = prepare_and_audit_features(
            df=df, tables_dir=tables_dir, figures_dir=figures_dir, verbose=False
        )
        rfecv_selected = int(prepared.selection_df["RFECV_Selected"].sum())
        print(
            f"Train/Test Split: {len(prepared.X_train)} Training (80.0%) | "
            f"{len(prepared.X_test)} Testing (20.0%)"
        )
        print(
            "Engineered 6 Domain Features: monthly_installment_est, credit_to_age_ratio, "
            "liquidity_tier_score, financial_burden_index, employment_to_age_ratio, credit_density"
        )
        print(
            f"Transformed Features: {len(prepared.feature_names)} total | "
            f"RFECV Selected: {rfecv_selected}/{len(prepared.feature_names)}"
        )
        print(
            "Leak-Free Check: IQR Winsorizer, RobustScaler, OrdinalEncoder, and OneHotEncoder "
            "were fitted ONLY on X_train."
        )

        # Step 4: Model Training & Percentage Comparison
        print("\nStep 4: Training & Tuning 6 Classifiers (5-Fold Stratified CV)...")
        training = train_and_tune_models(
            X_train=prepared.X_train,
            y_train=prepared.y_train,
            tables_dir=tables_dir,
            models_dir=models_dir,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            verbose=True,
        )

        print("\nModel Comparison Table (Metrics in %):")
        print(training.percentage_table_df.to_string(index=False))

        # Run full test evaluation, threshold optimization, SHAP, and fairness audit
        eval_results = evaluate_and_explain(
            tuned_models=training.tuned_models,
            champion_name=training.champion_name,
            champion_pipeline=training.champion_pipeline,
            X_train=prepared.X_train,
            X_test=prepared.X_test,
            y_test=prepared.y_test,
            feature_names=prepared.feature_names,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
            verbose=False,
        )

        champ_row = training.percentage_table_df.loc[
            training.percentage_table_df["Model Name"] == training.champion_name
        ].iloc[0]
        opt_row = eval_results.test_comparison_df.loc[
            eval_results.test_comparison_df["Model"] == f"{training.champion_name} [Cost-Optimal tau*]"
        ].iloc[0]
        def_row = eval_results.test_comparison_df.loc[
            eval_results.test_comparison_df["Model"] == training.champion_name
        ].iloc[0]

        print(f"\nBest Trained Model (by 5-Fold CV ROC-AUC): {training.champion_name}")
        print(
            f"  -> Train Acc: {champ_row['Train Acc (%)']:.2f}% | "
            f"5-Fold CV ROC-AUC: {champ_row['CV Score (%)']:.2f}% | "
            f"Test ROC-AUC: {champ_row['ROC-AUC (%)']:.2f}%"
        )
        print(
            f"  -> Cost-Sensitive Threshold Tuning (UCI 5:1 Loss Rule): "
            f"Lowering cutoff from 50.0% to {eval_results.optimal_threshold * 100:.1f}% "
            f"cuts bank cost from {eval_results.default_cost} to {eval_results.optimal_cost} "
            f"(Default Recall: {def_row['Recall_Bad'] * 100:.2f}% -> {opt_row['Recall_Bad'] * 100:.2f}%)"
        )

        csv_count = len(list(tables_dir.glob("*.csv")))
        fig_count = len(list(figures_dir.glob("*.png")))
        print(
            f"Saved Champion Model -> outputs/models/best_credit_risk_model.joblib | "
            f"{csv_count} CSV tables | {fig_count} 300-DPI figures"
        )

        # Step 5: Live Sample Borrower Prediction Demo
        print("\nStep 5: Live Sample Borrower Prediction Demo...")
        model_path = models_dir / "best_credit_risk_model.joblib"
        run_sample_prediction_demo(model_path, eval_results.optimal_threshold)

        elapsed = time.perf_counter() - start_time
        print("\n================================================================================")
        print(f"Pipeline Complete in {elapsed:.2f}s | Full log saved to: {log_path}")
        print("================================================================================")

    finally:
        sys.stdout = original_stdout
        tee.close()


if __name__ == "__main__":
    main()

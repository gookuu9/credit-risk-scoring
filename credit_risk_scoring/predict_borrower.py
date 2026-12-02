"""Interactive Viva Demo Script for Credit Risk Scoring (Group 3).

Loads the trained champion model (outputs/models/best_credit_risk_model.joblib)
and provides two modes:
    1. Run 3 built-in borrower profiles (Low Risk, Borderline, High Risk) with
       default probabilities and top contributing factors.
    2. Enter custom applicant values interactively (press Enter for defaults).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from src.data_loader import CODE_MAPPINGS

MODEL_PATH = Path(__file__).resolve().parent / "outputs" / "models" / "best_credit_risk_model.joblib"
OPTIMAL_THRESHOLD = 0.19
STANDARD_THRESHOLD = 0.50


def _default_borrower_template() -> Dict[str, Any]:
    """Return a valid baseline 20-attribute applicant dictionary."""
    return {
        "checking_status": "0 to < 200 DM",
        "duration_months": 24,
        "credit_history": "Existing Paid Duly",
        "purpose": "Radio / Television",
        "credit_amount": 3000,
        "savings_status": "100 to < 500 DM",
        "employment_since": "1 to < 4 Years",
        "installment_rate_pct": 3,
        "personal_status_sex": "Male: Single",
        "other_debtors_guarantors": "None",
        "residence_since_years": 2,
        "property_type": "Car or Other",
        "age_years": 32,
        "other_installment_plans": "None",
        "housing_type": "Own",
        "existing_credits_count": 1,
        "job_qualification": "Skilled Employee / Official",
        "dependents_count": 1,
        "telephone": "Yes (Registered)",
        "foreign_worker": "Yes",
    }


def _explain_single_borrower(model: Any, applicant_df: pd.DataFrame, top_k: int = 4) -> List[Tuple[str, float]]:
    """Compute top local feature contributions for one borrower using TreeExplainer."""
    prep_steps = [
        (name, step) for name, step in model.steps if name not in ("smote", "clf")
    ]
    preprocessor = Pipeline(steps=prep_steps)
    clf = model.named_steps["clf"]
    ct = preprocessor.named_steps["column_transformer"]
    feature_names = list(ct.get_feature_names_out())

    transformed = preprocessor.transform(applicant_df)
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(transformed)
    if isinstance(shap_vals, list):
        row_vals = np.asarray(shap_vals[-1])[0]
    else:
        row_vals = np.asarray(shap_vals)[0]

    top_idx = np.argsort(np.abs(row_vals))[::-1][:top_k]
    return [(feature_names[i], float(row_vals[i])) for i in top_idx]


def _score_and_print(
    model: Any,
    label: str,
    applicant: Dict[str, Any],
    show_factors: bool = True,
) -> None:
    """Predict default risk percentage, model confidence, and lending decision."""
    applicant_df = pd.DataFrame([applicant])
    prob_default = float(model.predict_proba(applicant_df)[0, 1])
    confidence = 1.0 - prob_default

    decision_std = "REJECT (Bad Risk)" if prob_default >= STANDARD_THRESHOLD else "APPROVE (Good Risk)"
    decision_cost = (
        "REJECT / REVIEW (High 5:1 Loss Risk)"
        if prob_default >= OPTIMAL_THRESHOLD
        else "APPROVE (Good Risk)"
    )

    print(f"\n=== {label} ===")
    print(
        f"Profile: Checking='{applicant['checking_status']}', Savings='{applicant['savings_status']}', "
        f"Loan={applicant['credit_amount']} DM / {applicant['duration_months']} mos, "
        f"Age={applicant['age_years']}, History='{applicant['credit_history']}'"
    )
    print(f"  -> Default Risk (%)           : {prob_default * 100:.2f}%")
    print(f"  -> Model Repayment Confidence : {confidence * 100:.2f}%")
    print(f"  -> Decision (Standard 50.0%)  : {decision_std}")
    print(f"  -> Decision (Cost-Opt 19.0%)  : {decision_cost}")

    if show_factors:
        try:
            drivers = _explain_single_borrower(model, applicant_df, top_k=4)
            print("  -> Top Contributing Factors   :")
            for feat, val in drivers:
                direction = "increases risk" if val > 0 else "reduces risk"
                print(f"       * {feat} ({val:+.4f}, {direction})")
        except Exception:
            pass


def run_builtin_profiles(model: Any) -> None:
    """Run Option 1: 3 representative built-in test borrower profiles."""
    low_risk = _default_borrower_template()
    low_risk.update(
        {
            "checking_status": ">= 200 DM / Salary",
            "duration_months": 12,
            "credit_history": "Critical / Other Credits",
            "credit_amount": 1800,
            "savings_status": ">= 1000 DM",
            "employment_since": ">= 7 Years",
            "installment_rate_pct": 2,
            "property_type": "Real Estate",
            "age_years": 42,
        }
    )

    borderline = _default_borrower_template()
    borderline.update(
        {
            "checking_status": "0 to < 200 DM",
            "duration_months": 18,
            "credit_history": "Existing Paid Duly",
            "credit_amount": 2600,
            "savings_status": "500 to < 1000 DM",
            "employment_since": "4 to < 7 Years",
            "installment_rate_pct": 2,
            "age_years": 31,
        }
    )

    high_risk = _default_borrower_template()
    high_risk.update(
        {
            "checking_status": "< 0 DM",
            "duration_months": 48,
            "credit_history": "No Credits / All Paid",
            "purpose": "Education",
            "credit_amount": 9200,
            "savings_status": "< 100 DM",
            "employment_since": "Unemployed",
            "installment_rate_pct": 4,
            "property_type": "Unknown / No Property",
            "other_installment_plans": "Bank",
            "housing_type": "Rent",
            "age_years": 22,
        }
    )

    _score_and_print(model, "Profile 1: Low-Risk Applicant", low_risk, show_factors=True)
    _score_and_print(model, "Profile 2: Borderline Applicant", borderline, show_factors=True)
    _score_and_print(model, "Profile 3: High-Risk Applicant", high_risk, show_factors=True)


def _prompt_choice(prompt_text: str, options: List[str], default_val: str) -> str:
    """Prompt user to pick an option by number or press Enter for default."""
    print(f"\n{prompt_text} [Default: {default_val}]")
    for idx, opt in enumerate(options, start=1):
        print(f"  {idx}. {opt}")
    raw = input("Select number (or Enter for default): ").strip()
    if not raw:
        return default_val
    if raw.isdigit() and 1 <= int(raw) <= len(options):
        return options[int(raw) - 1]
    if raw in options:
        return raw
    print(f"Invalid choice '{raw}', using default '{default_val}'.")
    return default_val


def _prompt_int(prompt_text: str, default_val: int, min_val: int = 1) -> int:
    """Prompt user for an integer with a default fallback."""
    raw = input(f"{prompt_text} [Default: {default_val}]: ").strip()
    if not raw:
        return default_val
    try:
        val = int(raw)
        return max(min_val, val)
    except ValueError:
        print(f"Invalid number '{raw}', using default {default_val}.")
        return default_val


def run_custom_applicant(model: Any) -> None:
    """Run Option 2: Interactive custom borrower input with defaults."""
    applicant = _default_borrower_template()
    print("\nEnter custom applicant details (press Enter to accept any default):")

    applicant["checking_status"] = _prompt_choice(
        "Checking Account Status",
        list(CODE_MAPPINGS["checking_status"].values()),
        applicant["checking_status"],
    )
    applicant["duration_months"] = _prompt_int("Loan Duration (months)", applicant["duration_months"])
    applicant["credit_amount"] = _prompt_int("Credit Amount (DM)", applicant["credit_amount"], min_val=100)
    applicant["savings_status"] = _prompt_choice(
        "Savings Account Status",
        list(CODE_MAPPINGS["savings_status"].values()),
        applicant["savings_status"],
    )
    applicant["employment_since"] = _prompt_choice(
        "Employment Tenure",
        list(CODE_MAPPINGS["employment_since"].values()),
        applicant["employment_since"],
    )
    applicant["age_years"] = _prompt_int("Applicant Age (years)", applicant["age_years"], min_val=18)
    applicant["purpose"] = _prompt_choice(
        "Loan Purpose",
        list(CODE_MAPPINGS["purpose"].values()),
        applicant["purpose"],
    )
    applicant["credit_history"] = _prompt_choice(
        "Credit History",
        list(CODE_MAPPINGS["credit_history"].values()),
        applicant["credit_history"],
    )

    _score_and_print(model, "Custom Applicant Assessment", applicant, show_factors=True)


def main() -> None:
    """Launch the interactive Credit Risk Scoring viva demo."""
    if not MODEL_PATH.exists():
        print(f"Trained model not found at: {MODEL_PATH}")
        print("Please run 'python3 run_project.py' first to train and save the model.")
        return

    model = joblib.load(MODEL_PATH)

    print("================================================================================")
    print("CREDIT RISK SCORING - INTERACTIVE LIVE DEMO (CSE 2793, GROUP 3)")
    print("================================================================================")
    print("1. Run 3 built-in test profiles (Low Risk, Borderline, High Risk)")
    print("2. Enter custom applicant details interactively")

    choice = input("\nChoose an option (1 or 2) [Default: 1]: ").strip() or "1"
    if choice == "2":
        run_custom_applicant(model)
    else:
        run_builtin_profiles(model)


if __name__ == "__main__":
    main()

"""Official UCI Statlog (German Credit Data) ingestion and schema mapping.

Fetches dataset ID=144 via ``ucimlrepo.fetch_ucirepo`` as the primary source,
with an automatic fallback to the canonical UCI archive ``german.data`` URL.
Maps all 20 predictor attributes from symbolic codes (A11-A202) to readable
domain labels and converts the target to binary ML encoding (0=Good, 1=Bad).
"""

from __future__ import annotations

import logging
import ssl
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import certifi
import pandas as pd

# Bind Python's default HTTPS context to certifi's CA bundle (fixes macOS Python 3.13 SSL)
ssl._create_default_https_context = lambda: ssl.create_default_context(
    cafile=certifi.where()
)

LOGGER = logging.getLogger(__name__)

UCI_DATASET_ID: int = 144
UCI_FALLBACK_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)
RAW_CACHE_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "german_credit_uci.csv"
)

FEATURE_COLUMNS: List[str] = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment_since",
    "installment_rate_pct",
    "personal_status_sex",
    "other_debtors_guarantors",
    "residence_since_years",
    "property_type",
    "age_years",
    "other_installment_plans",
    "housing_type",
    "existing_credits_count",
    "job_qualification",
    "dependents_count",
    "telephone",
    "foreign_worker",
]

TARGET_COLUMN: str = "credit_risk"

NUMERICAL_FEATURES: List[str] = [
    "duration_months",
    "credit_amount",
    "installment_rate_pct",
    "residence_since_years",
    "age_years",
    "existing_credits_count",
    "dependents_count",
]

CATEGORICAL_FEATURES: List[str] = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_since",
    "personal_status_sex",
    "other_debtors_guarantors",
    "property_type",
    "other_installment_plans",
    "housing_type",
    "job_qualification",
    "telephone",
    "foreign_worker",
]

CODE_MAPPINGS: Dict[str, Dict[str, str]] = {
    "checking_status": {
        "A11": "< 0 DM",
        "A12": "0 to < 200 DM",
        "A13": ">= 200 DM / Salary",
        "A14": "No Checking Account",
    },
    "credit_history": {
        "A30": "No Credits / All Paid",
        "A31": "All Paid at This Bank",
        "A32": "Existing Paid Duly",
        "A33": "Delay in Past",
        "A34": "Critical / Other Credits",
    },
    "purpose": {
        "A40": "Car (New)",
        "A41": "Car (Used)",
        "A42": "Furniture / Equipment",
        "A43": "Radio / Television",
        "A44": "Domestic Appliances",
        "A45": "Repairs",
        "A46": "Education",
        "A47": "Vacation",
        "A48": "Retraining",
        "A49": "Business",
        "A410": "Others",
    },
    "savings_status": {
        "A61": "< 100 DM",
        "A62": "100 to < 500 DM",
        "A63": "500 to < 1000 DM",
        "A64": ">= 1000 DM",
        "A65": "Unknown / No Savings Account",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "< 1 Year",
        "A73": "1 to < 4 Years",
        "A74": "4 to < 7 Years",
        "A75": ">= 7 Years",
    },
    "personal_status_sex": {
        "A91": "Male: Divorced/Separated",
        "A92": "Female: Divorced/Separated/Married",
        "A93": "Male: Single",
        "A94": "Male: Married/Widowed",
        "A95": "Female: Single",
    },
    "other_debtors_guarantors": {
        "A101": "None",
        "A102": "Co-Applicant",
        "A103": "Guarantor",
    },
    "property_type": {
        "A121": "Real Estate",
        "A122": "Building Society / Life Ins.",
        "A123": "Car or Other",
        "A124": "Unknown / No Property",
    },
    "other_installment_plans": {
        "A141": "Bank",
        "A142": "Stores",
        "A143": "None",
    },
    "housing_type": {
        "A151": "Rent",
        "A152": "Own",
        "A153": "For Free",
    },
    "job_qualification": {
        "A171": "Unemployed / Unskilled Non-Res",
        "A172": "Unskilled Resident",
        "A173": "Skilled Employee / Official",
        "A174": "Management / Self-Employed",
    },
    "telephone": {
        "A191": "None",
        "A192": "Yes (Registered)",
    },
    "foreign_worker": {
        "A201": "Yes",
        "A202": "No",
    },
}


def _save_raw_cache(raw_df: pd.DataFrame, cache_path: Path = RAW_CACHE_PATH) -> None:
    """Persist a verified raw UCI dataset snapshot locally for offline reproducibility."""
    assert raw_df.shape == (1000, 21), f"Expected raw shape (1000, 21), got {raw_df.shape}"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(cache_path, index=False)


def _fetch_raw_dataframe() -> Tuple[pd.DataFrame, str]:
    """Fetch raw German Credit dataframe via 3-tier cache, ucimlrepo, or UCI URL."""
    # Tier 1: Local raw cache
    if RAW_CACHE_PATH.exists():
        raw_df = pd.read_csv(RAW_CACHE_PATH)
        if raw_df.shape == (1000, 21):
            return raw_df, f"local raw cache ({RAW_CACHE_PATH})"
        LOGGER.warning(
            "Cached file %s had unexpected shape %s; re-fetching from UCI.",
            RAW_CACHE_PATH,
            raw_df.shape,
        )

    # Tier 2: Official ucimlrepo fetch with certifi-verified SSL
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=UCI_DATASET_ID)
        features = dataset.data.features.copy()
        targets = dataset.data.targets.copy()
        raw_df = pd.concat([features, targets], axis=1)
        raw_df.columns = FEATURE_COLUMNS + ["raw_target"]
        _save_raw_cache(raw_df)
        return raw_df, f"ucimlrepo (UCI Dataset ID={UCI_DATASET_ID}, cached to {RAW_CACHE_PATH.name})"
    except Exception as exc:
        LOGGER.warning(
            "ucimlrepo fetch failed (%s). Falling back to direct UCI URL: %s",
            exc,
            UCI_FALLBACK_URL,
        )

    # Tier 3: Direct UCI archive URL via urllib + certifi SSL context
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(UCI_FALLBACK_URL, context=ssl_ctx, timeout=30) as resp:
        raw_df = pd.read_csv(
            resp,
            sep=r"\s+",
            header=None,
            names=FEATURE_COLUMNS + ["raw_target"],
        )
    _save_raw_cache(raw_df)
    return raw_df, f"UCI archive direct URL ({UCI_FALLBACK_URL}, cached to {RAW_CACHE_PATH.name})"


def load_german_credit_data(verbose: bool = True) -> pd.DataFrame:
    """Load, decode, validate, and return the Statlog German Credit dataset.

    Returns:
        pd.DataFrame: Clean dataframe of shape (1000, 21) with 20 human-readable
            predictor columns and binary target ``credit_risk`` (0=Good, 1=Bad).
    """
    raw_df, source_used = _fetch_raw_dataframe()
    if verbose:
        print(f"Source: {source_used}")

    df = raw_df.copy()

    # Decode symbolic UCI codes into interpretable domain labels
    for col, mapping in CODE_MAPPINGS.items():
        df[col] = df[col].astype(str).str.strip()
        unmapped = set(df[col].unique()) - set(mapping.keys())
        if unmapped:
            raise ValueError(f"Unmapped UCI codes in '{col}': {unmapped}")
        df[col] = df[col].map(mapping)

    # Ensure integer types for numerical attributes
    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)

    # Remap UCI target: 1 (Good) -> 0, 2 (Bad/Default) -> 1
    raw_target = pd.to_numeric(df.pop("raw_target"), errors="raise").astype(int)
    if not set(raw_target.unique()).issubset({1, 2}):
        raise ValueError(f"Unexpected target values: {raw_target.unique()}")
    df[TARGET_COLUMN] = raw_target.map({1: 0, 2: 1}).astype(int)

    # Structural assertions
    assert df.shape == (1000, 21), f"Expected (1000, 21), got {df.shape}"
    assert df.isna().sum().sum() == 0, "Dataset contains unexpected missing values."

    good_count = int((df[TARGET_COLUMN] == 0).sum())
    bad_count = int((df[TARGET_COLUMN] == 1).sum())
    assert good_count == 700 and bad_count == 300, (
        f"Unexpected class counts: Good={good_count}, Bad={bad_count}"
    )

    return df

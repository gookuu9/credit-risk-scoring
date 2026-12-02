"""Exploratory Data Analysis, Statistical Hypothesis Testing, and EDA Visualizations.

Generates:
    - outputs/tables/01_data_quality_audit.csv
    - outputs/tables/02_numerical_summary_stats.csv
    - outputs/tables/03_statistical_hypothesis_tests.csv
    - outputs/figures/fig01_target_class_distribution.png
    - outputs/figures/fig02_numerical_distributions_by_risk.png
    - outputs/figures/fig03_categorical_default_rates.png
    - outputs/figures/fig04_correlation_heatmap.png
    - outputs/figures/fig05_outlier_iqr_boxplots.png
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .data_loader import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COLUMN

GOOD_COLOR = "#1B7F79"
BAD_COLOR = "#D64545"
ACCENT_BLUE = "#2B5B84"

INFORMATIVE_TOKENS: Dict[str, str] = {
    "checking_status": "No Checking Account",
    "savings_status": "Unknown / No Savings Account",
    "property_type": "Unknown / No Property",
}


def _configure_plot_style() -> None:
    """Apply consistent publication-grade matplotlib/seaborn styling."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
        }
    )


def run_data_quality_audit(
    df: pd.DataFrame, tables_dir: Path, verbose: bool = False
) -> pd.DataFrame:
    """Audit schema, missing values, duplicates, and informative domain tokens."""
    dup_count = int(df.duplicated().sum())
    total_nan = int(df.isna().sum().sum())

    records: List[Dict[str, object]] = []
    for col in df.columns:
        token_info = "-"
        if col in INFORMATIVE_TOKENS:
            token = INFORMATIVE_TOKENS[col]
            token_count = int((df[col] == token).sum())
            token_info = f"{token}: {token_count} ({token_count / len(df):.1%})"

        sample_vals = ", ".join(map(str, df[col].unique()[:3]))
        records.append(
            {
                "Column": col,
                "Role": "Target" if col == TARGET_COLUMN else (
                    "Numerical" if col in NUMERICAL_FEATURES else "Categorical"
                ),
                "Dtype": str(df[col].dtype),
                "Non_Null_Count": int(df[col].notna().sum()),
                "Missing_NaN_Count": int(df[col].isna().sum()),
                "Unique_Count": int(df[col].nunique()),
                "Dataset_Duplicate_Rows": dup_count,
                "Informative_Domain_Tokens": token_info,
                "Sample_Values": sample_vals,
            }
        )

    audit_df = pd.DataFrame(records)
    out_path = tables_dir / "01_data_quality_audit.csv"
    audit_df.to_csv(out_path, index=False)

    if verbose:
        print(f"Data Quality Audit -> Duplicates: {dup_count}, Total NaNs: {total_nan}")
    return audit_df


def compute_numerical_summary(
    df: pd.DataFrame, tables_dir: Path, verbose: bool = False
) -> pd.DataFrame:
    """Compute descriptive stats and 1.5*IQR outlier counts for numerical features."""
    rows: List[Dict[str, object]] = []
    for col in NUMERICAL_FEATURES:
        series = df[col].astype(float)
        q25 = float(series.quantile(0.25))
        median = float(series.quantile(0.50))
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower = q25 - 1.5 * iqr
        upper = q75 + 1.5 * iqr
        outliers = int(((series < lower) | (series > upper)).sum())

        rows.append(
            {
                "Feature": col,
                "Count": int(series.count()),
                "Mean": round(float(series.mean()), 3),
                "Std_Dev": round(float(series.std(ddof=1)), 3),
                "Min": round(float(series.min()), 3),
                "Q25": round(q25, 3),
                "Median": round(median, 3),
                "Q75": round(q75, 3),
                "IQR": round(iqr, 3),
                "Max": round(float(series.max()), 3),
                "Skewness": round(float(series.skew()), 3),
                "Kurtosis": round(float(series.kurtosis()), 3),
                "IQR_Lower_Bound": round(lower, 3),
                "IQR_Upper_Bound": round(upper, 3),
                "IQR_Outlier_Count": outliers,
                "IQR_Outlier_Pct": round(100.0 * outliers / len(series), 2),
            }
        )

    summary_df = pd.DataFrame(rows)
    out_path = tables_dir / "02_numerical_summary_stats.csv"
    summary_df.to_csv(out_path, index=False)
    if verbose:
        print(f"Numerical Summary Stats saved: {out_path}")
    return summary_df


def run_hypothesis_tests(
    df: pd.DataFrame, tables_dir: Path, verbose: bool = False
) -> pd.DataFrame:
    """Run Mann-Whitney U (numerical) and Pearson Chi-Square (categorical) tests."""
    rows: List[Dict[str, object]] = []
    good_mask = df[TARGET_COLUMN] == 0
    bad_mask = df[TARGET_COLUMN] == 1

    # Two-sided Mann-Whitney U tests on all 7 numerical features
    for col in NUMERICAL_FEATURES:
        g_vals = df.loc[good_mask, col].astype(float)
        b_vals = df.loc[bad_mask, col].astype(float)
        u_stat, p_val = stats.mannwhitneyu(g_vals, b_vals, alternative="two-sided")
        # Rank-biserial correlation effect size
        n1, n2 = len(g_vals), len(b_vals)
        effect_size = abs(1.0 - (2.0 * u_stat) / (n1 * n2))
        rows.append(
            {
                "Feature": col,
                "Feature_Type": "Numerical",
                "Statistical_Test": "Mann-Whitney U (two-sided)",
                "Test_Statistic": round(float(u_stat), 4),
                "Degrees_of_Freedom": "-",
                "P_Value": float(f"{p_val:.6e}"),
                "Effect_Size": round(float(effect_size), 4),
                "Effect_Metric": "Rank-Biserial r",
                "Significant_Alpha_0_05": bool(p_val < 0.05),
                "Group_Summary": (
                    f"Good Med={g_vals.median():.1f} (Mean={g_vals.mean():.1f}) | "
                    f"Bad Med={b_vals.median():.1f} (Mean={b_vals.mean():.1f})"
                ),
            }
        )

    # Pearson Chi-Square tests on all 13 categorical features
    for col in CATEGORICAL_FEATURES:
        ct = pd.crosstab(df[col], df[TARGET_COLUMN])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n_obs = ct.to_numpy().sum()
        min_dim = max(1, min(ct.shape) - 1)
        cramers_v = float(np.sqrt(chi2 / (n_obs * min_dim)))
        default_rates = df.groupby(col)[TARGET_COLUMN].mean()
        worst_cat = default_rates.idxmax()
        worst_rate = default_rates.max()
        rows.append(
            {
                "Feature": col,
                "Feature_Type": "Categorical",
                "Statistical_Test": "Pearson Chi-Square",
                "Test_Statistic": round(float(chi2), 4),
                "Degrees_of_Freedom": int(dof),
                "P_Value": float(f"{p_val:.6e}"),
                "Effect_Size": round(cramers_v, 4),
                "Effect_Metric": "Cramer's V",
                "Significant_Alpha_0_05": bool(p_val < 0.05),
                "Group_Summary": f"Highest Default: {worst_cat} ({worst_rate:.1%})",
            }
        )

    test_df = pd.DataFrame(rows).sort_values("P_Value", ascending=True).reset_index(drop=True)
    out_path = tables_dir / "03_statistical_hypothesis_tests.csv"
    test_df.to_csv(out_path, index=False)

    sig_count = int(test_df["Significant_Alpha_0_05"].sum())
    if verbose:
        print(f"Hypothesis Tests complete: {sig_count}/{len(test_df)} features significant (p < 0.05).")
    return test_df


def _plot_fig01_target_distribution(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot fig01: Side-by-side bar and pie chart of target class imbalance."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    labels = ["Good Credit Risk (0)", "Bad Credit Risk / Default (1)"]
    colors = [GOOD_COLOR, BAD_COLOR]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="#222222", width=0.55)
    axes[0].set_title("Class Count Distribution (N = 1,000)")
    axes[0].set_ylabel("Number of Borrowers")
    axes[0].set_ylim(0, 820)
    for bar, count in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 15,
            f"{count} ({count / len(df):.1%})",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels=labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        explode=(0.0, 0.06),
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontweight("bold")
    axes[1].set_title("Target Proportion (70:30 Class Imbalance)")

    fig.suptitle(
        "Figure 1: Target Class Distribution in UCI Statlog German Credit Dataset",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig01_target_class_distribution.png")
    plt.close(fig)


def _plot_fig02_numerical_distributions(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot fig02: 2x2 KDE + histogram grid stratified by credit risk."""
    features = [
        ("credit_amount", "Credit Amount (Deutsche Mark)"),
        ("duration_months", "Loan Duration (Months)"),
        ("age_years", "Applicant Age (Years)"),
        ("installment_rate_pct", "Installment Rate (% Disposable Income)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    axes = axes.ravel()

    plot_df = df.copy()
    plot_df["Risk Class"] = plot_df[TARGET_COLUMN].map({0: "Good (0)", 1: "Bad / Default (1)"})

    for ax, (col, title) in zip(axes, features):
        sns.histplot(
            data=plot_df,
            x=col,
            hue="Risk Class",
            kde=True,
            stat="density",
            common_norm=False,
            palette={"Good (0)": GOOD_COLOR, "Bad / Default (1)": BAD_COLOR},
            alpha=0.35,
            bins=22 if col != "installment_rate_pct" else 4,
            ax=ax,
        )
        good_med = df.loc[df[TARGET_COLUMN] == 0, col].median()
        bad_med = df.loc[df[TARGET_COLUMN] == 1, col].median()
        ax.axvline(good_med, color=GOOD_COLOR, linestyle="--", linewidth=1.4, label=f"Good Med: {good_med:.0f}")
        ax.axvline(bad_med, color=BAD_COLOR, linestyle="-.", linewidth=1.4, label=f"Bad Med: {bad_med:.0f}")
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        "Figure 2: Numerical Feature Distributions Stratified by Credit Risk",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig02_numerical_distributions_by_risk.png")
    plt.close(fig)


def _plot_fig03_categorical_default_rates(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot fig03: 2x2 horizontal bars of empirical default rates across key categoricals."""
    panels = [
        ("checking_status", "Checking Account Status"),
        ("credit_history", "Credit History"),
        ("savings_status", "Savings Account / Bonds"),
        ("housing_type", "Housing Status"),
    ]
    baseline_rate = float(df[TARGET_COLUMN].mean())
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    axes = axes.ravel()

    for ax, (col, title) in zip(axes, panels):
        grp = (
            df.groupby(col)[TARGET_COLUMN]
            .agg(["mean", "count"])
            .sort_values("mean", ascending=True)
        )
        colors = [BAD_COLOR if rate >= baseline_rate else GOOD_COLOR for rate in grp["mean"]]
        y_pos = np.arange(len(grp))
        bars = ax.barh(y_pos, grp["mean"] * 100.0, color=colors, edgecolor="#222222", height=0.6)
        ax.axvline(
            baseline_rate * 100.0,
            color="#222222",
            linestyle="--",
            linewidth=1.3,
            label=f"Portfolio Baseline ({baseline_rate:.1%})",
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{idx} (n={cnt})" for idx, cnt in zip(grp.index, grp["count"])], fontsize=9)
        ax.set_xlim(0, max(65.0, float(grp["mean"].max() * 100.0) + 12.0))
        ax.set_xlabel("Empirical Default Rate (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.5)

        for bar, rate in zip(bars, grp["mean"]):
            ax.text(
                bar.get_width() + 1.0,
                bar.get_y() + bar.get_height() / 2.0,
                f"{rate:.1%}",
                va="center",
                ha="left",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        "Figure 3: Empirical Default Rates Across Key Categorical Predictors (vs. 30% Baseline)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig03_categorical_default_rates.png")
    plt.close(fig)


def _plot_fig04_correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot fig04: Lower-triangle Spearman rank correlation heatmap."""
    cols = NUMERICAL_FEATURES + [TARGET_COLUMN]
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(9.5, 7.6))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Spearman Rank Correlation (rho)"},
        ax=ax,
    )
    ax.set_title(
        "Figure 4: Lower-Triangle Spearman Correlation Heatmap (Numerical Features & Target)",
        fontsize=12.5,
        pad=14,
    )
    plt.xticks(rotation=30, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(figures_dir / "fig04_correlation_heatmap.png")
    plt.close(fig)


def _plot_fig05_outlier_boxplots(df: pd.DataFrame, figures_dir: Path) -> None:
    """Plot fig05: Boxplot outlier diagnostics across Good vs. Bad risk."""
    cols = [
        ("credit_amount", "Credit Amount (DM)"),
        ("duration_months", "Duration (Months)"),
        ("age_years", "Age (Years)"),
    ]
    plot_df = df.copy()
    plot_df["Risk Class"] = plot_df[TARGET_COLUMN].map({0: "Good (0)", 1: "Bad (1)"})

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, (col, label) in zip(axes, cols):
        sns.boxplot(
            data=plot_df,
            x="Risk Class",
            y=col,
            hue="Risk Class",
            palette={"Good (0)": GOOD_COLOR, "Bad (1)": BAD_COLOR},
            legend=False,
            width=0.5,
            flierprops={"marker": "o", "markersize": 4.2, "alpha": 0.6},
            ax=ax,
        )
        q25 = df[col].quantile(0.25)
        q75 = df[col].quantile(0.75)
        upper_fence = q75 + 1.5 * (q75 - q25)
        n_outliers = int((df[col] > upper_fence).sum())
        ax.axhline(
            upper_fence,
            color="#333333",
            linestyle=":",
            linewidth=1.2,
            label=f"1.5xIQR Upper ({upper_fence:.0f}, n={n_outliers})",
        )
        ax.set_title(label)
        ax.set_xlabel("")
        ax.set_ylabel(label)
        ax.legend(fontsize=8.2, loc="upper right")

    fig.suptitle(
        "Figure 5: IQR Outlier Diagnostics Across Credit Risk Classes",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig05_outlier_iqr_boxplots.png")
    plt.close(fig)


def run_eda_pipeline(
    df: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
    verbose: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Execute full EDA audit, hypothesis testing, and 5 publication figures."""
    _configure_plot_style()
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    audit_df = run_data_quality_audit(df, tables_dir, verbose=verbose)
    summary_df = compute_numerical_summary(df, tables_dir, verbose=verbose)
    tests_df = run_hypothesis_tests(df, tables_dir, verbose=verbose)

    _plot_fig01_target_distribution(df, figures_dir)
    _plot_fig02_numerical_distributions(df, figures_dir)
    _plot_fig03_categorical_default_rates(df, figures_dir)
    _plot_fig04_correlation_heatmap(df, figures_dir)
    _plot_fig05_outlier_boxplots(df, figures_dir)

    if verbose:
        print(f"Generated 5 EDA figures (300 DPI) in: {figures_dir}")
    return {
        "audit": audit_df,
        "numerical_summary": summary_df,
        "hypothesis_tests": tests_df,
    }

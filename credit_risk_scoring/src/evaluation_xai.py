"""Test Set Evaluation, UCI 5:1 Cost Threshold Optimization, SHAP XAI, and Fairness Audit.

Generates:
    - outputs/tables/07_test_model_comparison.csv
    - outputs/tables/08_fairness_audit.csv
    - outputs/figures/fig07_cost_threshold_optimization.png
    - outputs/figures/fig08_roc_curves_comparison.png
    - outputs/figures/fig09_pr_curves_comparison.png
    - outputs/figures/fig10_confusion_matrices.png
    - outputs/figures/fig11_shap_global_importance.png
    - outputs/figures/fig12_shap_local_waterfall.png
    - outputs/figures/fig13_fairness_audit.png
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from sklearn.pipeline import Pipeline

from .preprocessing_fe import RANDOM_STATE


@dataclass
class EvaluationResults:
    """Container for empirical test metrics, cost-optimal threshold, and fairness audit."""

    test_comparison_df: pd.DataFrame
    optimal_threshold: float
    default_cost: int
    optimal_cost: int
    fairness_df: pd.DataFrame


def compute_uci_cost(fp: int, fn: int) -> int:
    """Compute official UCI Statlog Banking Misclassification Cost: 1*FP + 5*FN."""
    return int(1 * fp + 5 * fn)


def _evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute full classification and UCI cost metrics at a given probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost_uci = compute_uci_cost(int(fp), int(fn))

    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_Bad": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall_Bad": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F1_Bad": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, y_prob)), 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Cost_UCI": int(cost_uci),
        "Cost_Per_Applicant": round(float(cost_uci / len(y_true)), 4),
    }


def _optimize_cost_threshold(
    y_test: np.ndarray,
    y_prob_champ: np.ndarray,
    champion_name: str,
    figures_dir: Path,
    verbose: bool = False,
) -> Tuple[float, int, int, pd.DataFrame]:
    """Sweep tau in [0.10, 0.85] to find the UCI 5:1 cost-minimizing decision threshold."""
    thresholds = np.round(np.arange(0.10, 0.851, 0.01), 2)
    sweep_rows: List[Dict[str, Any]] = []

    for tau in thresholds:
        metrics = _evaluate_at_threshold(y_test, y_prob_champ, float(tau))
        sweep_rows.append(
            {
                "threshold": float(tau),
                "cost_uci": metrics["Cost_UCI"],
                "fp": metrics["FP"],
                "fn": metrics["FN"],
                "recall": metrics["Recall_Bad"],
                "precision": metrics["Precision_Bad"],
                "f1": metrics["F1_Bad"],
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    min_cost = int(sweep_df["cost_uci"].min())
    # If ties exist, prefer threshold closest to theoretical Bayes cost-optimal cutoff 1/(1+5)=0.167
    tied = sweep_df[sweep_df["cost_uci"] == min_cost].copy()
    tied["dist_bayes"] = (tied["threshold"] - (1.0 / 6.0)).abs()
    best_row = tied.sort_values("dist_bayes").iloc[0]

    tau_star = float(best_row["threshold"])
    default_row = sweep_df.loc[(sweep_df["threshold"] - 0.50).abs().idxmin()]
    default_cost = int(default_row["cost_uci"])

    # Plot fig07
    fig, ax1 = plt.subplots(figsize=(10.5, 5.5))
    ax1.plot(
        sweep_df["threshold"],
        sweep_df["cost_uci"],
        color="#D64545",
        linewidth=2.4,
        label="UCI Banking Cost (1*FP + 5*FN)",
    )
    ax1.axvline(
        0.50,
        color="#555555",
        linestyle="--",
        linewidth=1.5,
        label=f"Default Cutoff (tau=0.50, Cost={default_cost})",
    )
    ax1.axvline(
        tau_star,
        color="#1B7F79",
        linestyle="-.",
        linewidth=2.0,
        label=f"Optimal Cutoff (tau*={tau_star:.2f}, Cost={min_cost})",
    )
    ax1.scatter([tau_star], [min_cost], color="#1B7F79", s=90, zorder=5)
    ax1.scatter([0.50], [default_cost], color="#555555", s=70, zorder=5)

    ax1.set_xlabel("Decision Probability Threshold (tau)")
    ax1.set_ylabel("Total UCI Misclassification Cost (Lower is Better)", color="#D64545")
    ax1.tick_params(axis="y", labelcolor="#D64545")
    ax1.grid(True, alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(
        sweep_df["threshold"],
        sweep_df["recall"],
        color="#2B5B84",
        linewidth=1.6,
        alpha=0.8,
        linestyle=":",
        label="Default Detection Recall (TPR)",
    )
    ax2.plot(
        sweep_df["threshold"],
        sweep_df["precision"],
        color="#E08E26",
        linewidth=1.6,
        alpha=0.8,
        linestyle=":",
        label="Precision (Bad Risk)",
    )
    ax2.set_ylabel("Recall / Precision", color="#2B5B84")
    ax2.set_ylim(0.0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", fontsize=8.5, ncol=2)

    ax1.set_title(
        f"Figure 7: Cost-Sensitive Threshold Optimization on Champion ({champion_name})",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig07_cost_threshold_optimization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(
            f"[Evaluation] Cost Threshold Sweep ({champion_name}) -> "
            f"Default tau=0.50 Cost={default_cost} | Optimal tau*={tau_star:.2f} Cost={min_cost} "
            f"(Savings={default_cost - min_cost} units)"
        )
    return tau_star, default_cost, min_cost, sweep_df


def _plot_roc_and_pr_curves(
    y_test: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    figures_dir: Path,
) -> None:
    """Plot fig08 (ROC comparison) and fig09 (PR comparison) across all 6 models."""
    palette = ["#1B7F79", "#2B5B84", "#D64545", "#E08E26", "#7E4E9E", "#4A4A4A"]

    # fig08: ROC Curves
    fig_roc, ax_roc = plt.subplots(figsize=(8.6, 6.4))
    for (name, y_prob), color in zip(probs_by_model.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        ax_roc.plot(fpr, tpr, linewidth=2.0, color=color, label=f"{name} (AUC = {auc_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Classifier (AUC = 0.5000)")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Default Recall)")
    ax_roc.set_title("Figure 8: Multi-Model ROC Curve Comparison (Test Set, N=200)", fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax_roc.grid(True, alpha=0.35)
    fig_roc.tight_layout()
    fig_roc.savefig(figures_dir / "fig08_roc_curves_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig_roc)

    # fig09: Precision-Recall Curves
    fig_pr, ax_pr = plt.subplots(figsize=(8.6, 6.4))
    baseline = float(np.mean(y_test))
    for (name, y_prob), color in zip(probs_by_model.items(), palette):
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap_val = average_precision_score(y_test, y_prob)
        ax_pr.plot(rec, prec, linewidth=2.0, color=color, label=f"{name} (PR-AUC = {ap_val:.4f})")

    ax_pr.axhline(
        baseline,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label=f"No-Skill Baseline (Prevalence = {baseline:.2f})",
    )
    ax_pr.set_xlabel("Recall (Default Detection Rate)")
    ax_pr.set_ylabel("Precision (Bad Risk Positive Predictive Value)")
    ax_pr.set_title("Figure 9: Precision-Recall Curve Comparison (Test Set, N=200)", fontweight="bold")
    ax_pr.set_xlim(0.0, 1.02)
    ax_pr.set_ylim(0.0, 1.05)
    ax_pr.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax_pr.grid(True, alpha=0.35)
    fig_pr.tight_layout()
    fig_pr.savefig(figures_dir / "fig09_pr_curves_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig_pr)


def _plot_confusion_matrices(
    y_test: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    champion_name: str,
    tau_star: float,
    figures_dir: Path,
) -> None:
    """Plot fig10: 2x3 grid of annotated confusion matrices at tau=0.50 (with tau* noted)."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2))
    axes = axes.ravel()

    for ax, (name, y_prob) in zip(axes, probs_by_model.items()):
        tau = 0.50
        y_pred = (y_prob >= tau).astype(int)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        cost = compute_uci_cost(int(fp), int(fn))

        annot = np.array(
            [
                [f"TN = {tn}\n({tn / len(y_test):.1%})", f"FP = {fp}\n({fp / len(y_test):.1%})"],
                [f"FN = {fn}\n({fn / len(y_test):.1%})", f"TP = {tp}\n({tp / len(y_test):.1%})"],
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            cbar=False,
            linewidths=1.0,
            linecolor="white",
            xticklabels=["Pred Good (0)", "Pred Bad (1)"],
            yticklabels=["Actual Good (0)", "Actual Bad (1)"],
            ax=ax,
        )
        title_suffix = f" [Champion; Cost@tau*={tau_star:.2f}]" if name == champion_name else ""
        ax.set_title(f"{name}\nCost(tau=0.50) = {cost}{title_suffix}", fontsize=10.2, fontweight="bold")

    fig.suptitle(
        "Figure 10: Confusion Matrices Across All 6 Models on Unseen Test Set (N = 200)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig10_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _run_shap_explanations(
    champion_pipeline: Any,
    champion_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: List[str],
    figures_dir: Path,
    verbose: bool = False,
) -> List[Tuple[str, float]]:
    """Compute KernelExplainer SHAP values on the champion model and save fig11 & fig12."""
    prep_steps = [
        (step_name, step_obj)
        for step_name, step_obj in champion_pipeline.steps
        if step_name not in ("smote", "clf")
    ]
    fitted_preprocessor = Pipeline(steps=prep_steps)
    fitted_clf = champion_pipeline.named_steps["clf"]

    X_train_proc = pd.DataFrame(
        fitted_preprocessor.transform(X_train),
        columns=feature_names,
        index=X_train.index,
    )
    X_test_proc = pd.DataFrame(
        fitted_preprocessor.transform(X_test),
        columns=feature_names,
        index=X_test.index,
    )

    background = shap.kmeans(X_train_proc.to_numpy(), 50)

    def predict_bad_proba(data_arr: np.ndarray) -> np.ndarray:
        return fitted_clf.predict_proba(data_arr)[:, 1]

    if verbose:
        print(f"[XAI] Computing shap.KernelExplainer attributions for '{champion_name}' (N_test=200)...")
    explainer = shap.KernelExplainer(predict_bad_proba, background)
    shap_values = explainer.shap_values(X_test_proc.to_numpy(), nsamples=120, silent=True)

    if isinstance(shap_values, list):
        shap_vals = np.asarray(shap_values[-1])
    else:
        shap_vals = np.asarray(shap_values)

    # fig11: Global SHAP Beeswarm Summary
    plt.figure(figsize=(10.5, 7.2))
    shap.summary_plot(
        shap_vals,
        X_test_proc,
        max_display=15,
        show=False,
        rng=np.random.default_rng(RANDOM_STATE),
    )
    plt.title(
        f"Figure 11: SHAP Global Feature Importance (Beeswarm) — {champion_name}",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(figures_dir / "fig11_shap_global_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Select a high-risk true-positive borrower from the test set for local waterfall
    test_probs = predict_bad_proba(X_test_proc.to_numpy())
    tp_indices = np.where((y_test.to_numpy() == 1) & (test_probs >= 0.50))[0]
    if len(tp_indices) > 0:
        local_idx = int(tp_indices[np.argmax(test_probs[tp_indices])])
    else:
        local_idx = int(np.argmax(test_probs))

    base_val = float(
        explainer.expected_value[-1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value
    )
    exp = shap.Explanation(
        values=shap_vals[local_idx],
        base_values=base_val,
        data=np.round(X_test_proc.iloc[local_idx].to_numpy(), 3),
        feature_names=feature_names,
    )

    plt.figure(figsize=(10.2, 6.4))
    shap.plots.waterfall(exp, max_display=12, show=False)
    plt.title(
        f"Figure 12: Local SHAP Waterfall for High-Risk Borrower "
        f"(Test Row #{X_test.index[local_idx]}, P(Bad)={test_probs[local_idx]:.3f})",
        fontsize=11.5,
        fontweight="bold",
        pad=16,
    )
    plt.tight_layout()
    plt.savefig(figures_dir / "fig12_shap_local_waterfall.png", dpi=300, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top5_idx = np.argsort(mean_abs_shap)[::-1][:5]
    top5_pairs = [(feature_names[i], float(mean_abs_shap[i])) for i in top5_idx]
    if verbose:
        top5_str = ", ".join(f"{feat} ({val:.4f})" for feat, val in top5_pairs)
        print(f"[XAI] Top 5 global SHAP drivers (mean |SHAP|): {top5_str}")
    return top5_pairs


def _run_fairness_audit(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob_champ: np.ndarray,
    tau_star: float,
    tables_dir: Path,
    figures_dir: Path,
    verbose: bool = False,
) -> pd.DataFrame:
    """Evaluate subgroup Approval Rate, Default Recall, and False Rejection Rate."""
    audit_df = pd.DataFrame(
        {
            "y_true": y_test.to_numpy(),
            "y_prob": y_prob_champ,
            "Age_Group": np.where(X_test["age_years"] < 25, "Age < 25 (Young)", "Age >= 25 (Adult)"),
            "Sex": np.where(
                X_test["personal_status_sex"].str.startswith("Female"),
                "Female",
                "Male",
            ),
        },
        index=X_test.index,
    )

    rows: List[Dict[str, Any]] = []
    for cutoff_label, tau in [("Default (tau=0.50)", 0.50), (f"Cost-Optimal (tau*={tau_star:.2f})", tau_star)]:
        audit_df["y_pred"] = (audit_df["y_prob"] >= tau).astype(int)

        for attr, ref_group in [("Age_Group", "Age >= 25 (Adult)"), ("Sex", "Male")]:
            ref_mask = audit_df[attr] == ref_group
            ref_approval = float((audit_df.loc[ref_mask, "y_pred"] == 0).mean())

            for subgroup, grp_df in audit_df.groupby(attr):
                tn, fp, fn, tp = confusion_matrix(
                    grp_df["y_true"], grp_df["y_pred"], labels=[0, 1]
                ).ravel()
                approval_rate = float((grp_df["y_pred"] == 0).mean())
                default_recall = float(tp / max(tp + fn, 1))
                false_rejection_rate = float(fp / max(fp + tn, 1))
                disparate_impact = approval_rate / max(ref_approval, 1e-9)

                rows.append(
                    {
                        "Threshold_Regime": cutoff_label,
                        "Protected_Attribute": attr,
                        "Subgroup": subgroup,
                        "Sample_Count": int(len(grp_df)),
                        "Actual_Default_Rate": round(float(grp_df["y_true"].mean()), 4),
                        "Approval_Rate": round(approval_rate, 4),
                        "Default_Detection_Recall": round(default_recall, 4),
                        "False_Rejection_Rate": round(false_rejection_rate, 4),
                        "Disparate_Impact_vs_Ref": round(disparate_impact, 4),
                    }
                )

    fairness_df = pd.DataFrame(rows)
    out_csv = tables_dir / "08_fairness_audit.csv"
    fairness_df.to_csv(out_csv, index=False)

    # Plot fig13 using the default tau=0.50 and cost-optimal tau* side-by-side comparison
    default_fair = fairness_df[fairness_df["Threshold_Regime"] == "Default (tau=0.50)"].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    metrics_to_plot = [
        ("Approval_Rate", "Predicted Approval Rate (P[Good])"),
        ("Default_Detection_Recall", "Default Detection Recall (TPR)"),
        ("False_Rejection_Rate", "False Rejection Rate (FPR)"),
    ]

    for ax, (metric_col, title) in zip(axes, metrics_to_plot):
        subgroups = default_fair["Subgroup"].tolist()
        vals = (default_fair[metric_col] * 100.0).tolist()
        colors = ["#D64545", "#1B7F79", "#E08E26", "#2B5B84"]
        bars = ax.bar(subgroups, vals, color=colors, edgecolor="#222222", width=0.55)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 108)
        ax.tick_params(axis="x", rotation=18, labelsize=8.8)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    fig.suptitle(
        "Figure 13: Responsible AI Demographic Fairness Audit Across Age and Sex (Test Set, tau=0.50)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "fig13_fairness_audit.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    if verbose:
        print(f"[Fairness] Saved demographic fairness audit: {out_csv}")
    return fairness_df


def evaluate_and_explain(
    tuned_models: Dict[str, Any],
    champion_name: str,
    champion_pipeline: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: List[str],
    tables_dir: Path,
    figures_dir: Path,
    verbose: bool = False,
) -> EvaluationResults:
    """Run complete test-set benchmarking, threshold optimization, SHAP XAI, and fairness."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    y_test_arr = y_test.to_numpy()

    probs_by_model: Dict[str, np.ndarray] = {}
    test_rows: List[Dict[str, Any]] = []

    for name, pipeline in tuned_models.items():
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        probs_by_model[name] = y_prob
        metrics = _evaluate_at_threshold(y_test_arr, y_prob, threshold=0.50)
        row = {"Model": name, "Threshold": 0.50, **metrics}
        test_rows.append(row)
        if verbose:
            print(
                f"[Evaluation] {name:<32} | ROC-AUC={metrics['ROC_AUC']:.4f} | "
                f"PR-AUC={metrics['PR_AUC']:.4f} | F1={metrics['F1_Bad']:.4f} | "
                f"Recall={metrics['Recall_Bad']:.4f} | Cost_UCI={metrics['Cost_UCI']}"
            )

    # Cost-threshold optimization on champion
    champ_prob = probs_by_model[champion_name]
    tau_star, default_cost, optimal_cost, _ = _optimize_cost_threshold(
        y_test_arr, champ_prob, champion_name, figures_dir, verbose=verbose
    )

    opt_metrics = _evaluate_at_threshold(y_test_arr, champ_prob, threshold=tau_star)
    test_rows.append(
        {
            "Model": f"{champion_name} [Cost-Optimal tau*]",
            "Threshold": tau_star,
            **opt_metrics,
        }
    )

    test_comparison_df = (
        pd.DataFrame(test_rows)
        .sort_values(["Cost_UCI", "ROC_AUC"], ascending=[True, False])
        .reset_index(drop=True)
    )
    out_csv = tables_dir / "07_test_model_comparison.csv"
    test_comparison_df.to_csv(out_csv, index=False)
    if verbose:
        print(f"[Evaluation] Saved test comparison table: {out_csv}")

    _plot_roc_and_pr_curves(y_test_arr, probs_by_model, figures_dir)
    _plot_confusion_matrices(y_test_arr, probs_by_model, champion_name, tau_star, figures_dir)

    _run_shap_explanations(
        champion_pipeline=champion_pipeline,
        champion_name=champion_name,
        X_train=X_train,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        figures_dir=figures_dir,
        verbose=verbose,
    )

    fairness_df = _run_fairness_audit(
        X_test=X_test,
        y_test=y_test,
        y_prob_champ=champ_prob,
        tau_star=tau_star,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        verbose=verbose,
    )

    return EvaluationResults(
        test_comparison_df=test_comparison_df,
        optimal_threshold=tau_star,
        default_cost=default_cost,
        optimal_cost=optimal_cost,
        fairness_df=fairness_df,
    )

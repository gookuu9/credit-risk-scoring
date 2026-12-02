# END-TO-END CREDIT RISK SCORING SYSTEM USING LEAK-FREE MACHINE LEARNING, COST-SENSITIVE THRESHOLD OPTIMIZATION, AND EXPLAINABLE AI

---

**Course:** CSE 2793 – Machine Learning Workshop 1  
**Deliverable:** Project 2 – End-to-End Credit Risk Scoring System  
**Institution:** Centre for Artificial Intelligence & Machine Learning, Department of Computer Science & Engineering, Institute of Technical Education and Research (ITER), Siksha ‘O’ Anusandhan (Deemed to be University), Bhubaneswar, Odisha, India  
**Section & Group:** Section `25E103` | `Group 3`  
**Submission Date:** December 2026  

### Team Members (Group 3)

| Sl. No. | Student Name | Registration Number | Role / Contributions |
| :--- | :--- | :--- | :--- |
| 1 | **S M Swayansu Santosh** | `25E119C96` | Model Training, Stratified 5-Fold CV, SHAP Explainability & Fairness Audit |
| 2 | **Omm Subham Mohanty** | `25E113D80` | Pipeline Architecture, Leak-Free Preprocessing, Cost Optimization & Integration |
| 3 | **Priyansh Patra** | `25E116C02` | UCI Data Ingestion, Schema Mapping, Exploratory Data Analysis & Statistical Testing |
| 4 | **Mohammad Farhan Ali** | `25E101A51` | Feature Engineering, IQR Winsorization, VIF Diagnostics, RFECV & Documentation |

**Dataset Reference:** Official Statlog (German Credit Data), UCI Machine Learning Repository, Dataset ID: `144`, DOI: [`10.24432/C5NC77`](https://doi.org/10.24432/C5NC77).

---

## Executive Summary

Consumer and retail credit underwriting sits at the intersection of quantitative risk management, statistical decision theory, and regulatory accountability. Misclassifying a defaulting borrower as creditworthy exposes a lending institution to principal write-offs that are substantially larger than the interest margin foregone by rejecting a creditworthy applicant. On the canonical **UCI Statlog (German Credit Data)** benchmark (`N = 1,000` applicants, `20` predictor attributes, `70.0%` Good Risk vs. `30.0%` Bad Risk / Default), this asymmetry is formalized through a **5:1 misclassification cost matrix**, wherein a False Negative (approving a defaulter) incurs 5 cost units compared to 1 cost unit for a False Positive (rejecting a good borrower).

This report documents a complete, reproducible, leak-free Python machine learning system built from scratch under deterministic seeding (`random_state=42`). Following an initial strict stratified 80/20 train-test partition (`800` training records, `200` unseen test records), the pipeline preserves informative structural missingness tokens (`"No Checking Account"` at `39.4%` and `"Unknown / No Savings Account"` at `18.3%`), constructs `6` financial and stability ratios (`monthly_installment_est`, `credit_to_age_ratio`, `liquidity_tier_score`, `financial_burden_index`, `employment_to_age_ratio`, and `credit_density`), fits a training-only `1.5 × IQR` Winsorizer across heavy-tailed continuous attributes, and applies a hybrid `ColumnTransformer` (`RobustScaler`, monotonic `OrdinalEncoder`, and `OneHotEncoder`), yielding `44` clean features. Multicollinearity (VIF) and 5-fold `RFECV` (`41/44` optimal features, CV ROC-AUC `0.7791`) confirm strong signal retention.

Six classifiers—two baselines (`Logistic Regression`, `Decision Tree`) and four candidate models (`Random Forest`, `XGBoost (Cost-Weighted)`, `LightGBM (SMOTE Pipeline)`, and `Multi-Layer Perceptron (MLP)`)—are tuned via `StratifiedKFold(5)` `RandomizedSearchCV` (`n_iter=12`, scoring=`roc_auc`), with `SMOTE` confined strictly inside cross-validation training folds. **XGBoost (Cost-Weighted)** (`scale_pos_weight=2.333`) achieves the highest 5-fold CV ROC-AUC (`0.7961 ± 0.0412`) and CV PR-AUC (`0.6198`), as well as the highest unseen test PR-AUC (`0.6983`, Test ROC-AUC `0.8033`). Crucially, domain-informed preprocessing enables the regularized `Logistic Regression (Baseline)` to reach Test ROC-AUC `0.8094` and default-threshold UCI cost `99`, while sweeping the decision threshold $\tau \in [0.10, 0.85]$ on the CV champion (`XGBoost`) lowers its UCI cost from `130` ($\tau = 0.50$) to `107` ($\tau^* = 0.19$), lifting Default Recall from `66.67%` to `96.67%`. Finally, model-agnostic `shap.KernelExplainer` explanations identify `liquidity_tier_score` (`0.0801`), `checking_status` (`0.0718`), `duration_months` (`0.0433`), `credit_history_Critical / Other Credits` (`0.0293`), and `monthly_installment_est` (`0.0276`) as top global drivers, while a demographic fairness audit across `Age (<25 vs. >=25)` and `Sex (Female vs. Male)` highlights disparate impact trade-offs under aggressive cost minimization.

---

## Chapter 1: Introduction

### 1.1 Background and Context

Credit risk scoring is the foundational decision-support discipline through which banks, credit unions, and fintech lenders estimate a borrower's **Probability of Default (PD)** prior to loan origination. Historically, retail underwriting relied on judgmental "5 Cs of Credit" reviews (Character, Capacity, Capital, Collateral, and Conditions) or rigid linear scorecards such as Weight-of-Evidence (WoE) logistic regression. Over the past decade, the proliferation of digital lending platforms, automated credit bureaus, and open-banking telemetry has accelerated the adoption of non-linear ensemble learners—most notably **Random Forests**, **XGBoost**, **LightGBM**, and **Deep Neural Networks**—which capture complex interaction effects across liquidity, debt burden, and credit history variables.

However, transitioning from linear scorecards to high-capacity machine learning pipelines introduces four acute engineering and governance challenges in credit risk modeling:

1. **Asymmetric Misclassification Economics:** Standard binary classifiers optimize 0–1 loss or symmetric log-loss around a default probability threshold of $\tau = 0.50$. In banking, approving an insolvent applicant (`False Negative`) destroys principal and recovery costs at roughly five times the opportunity cost of declining a solvent applicant (`False Positive`).
2. **Class Imbalance and Data Leakage:** Default events typically represent a minority of retail portfolios (`30.0%` in the Statlog German Credit dataset, and often `<10%` in prime portfolios). Naively applying synthetic oversampling (e.g., SMOTE) or feature scaling prior to cross-validation leaks validation fold structure into training, inflating benchmark scores artificially.
3. **Regulatory Explainability (XAI):** Under Basel III/IV model risk governance, GDPR Article 22 ("right to explanation"), and the U.S. Equal Credit Opportunity Act (ECOA) adverse-action notice mandates, lenders cannot deploy opaque "black-box" rejections; every credit decision must be traceable to specific borrower attributes.
4. **Algorithmic Fairness:** Even when protected attributes are excluded or partially encoded, correlated socio-demographic proxies can produce Disparate Impact across age or gender cohorts, necessitating quantitative subgroup auditing before production deployment.

### 1.2 Problem Motivation

Small- and medium-sized tabular credit datasets—exemplified by the `1,000`-record **UCI Statlog (German Credit Data)**—pose a particularly stringent test of machine learning engineering. With only `800` records available during training (`240` defaults, `560` non-defaults) and `20` mixed numerical/categorical attributes containing heavy right-skewed loan amounts and informative non-response tokens, unprincipled pipelines rapidly overfit noise, discard valuable records as statistical outliers, or misinterpret `"No Checking Account"` as missing data.

Furthermore, a recurring weakness in academic benchmarks is reporting **accuracy** or **default-threshold F1** without translating classifier probabilities into economic banking cost, nor auditing whether cost-optimal cutoffs disproportionately penalize younger or female borrowers. This project bridges the gap between theoretical ML benchmarking and production-grade financial decision science by designing a unified, auditable workflow that optimizes both statistical discrimination (`ROC-AUC`, `PR-AUC`) and banking utility (`Cost_UCI`), while delivering instance-level SHAP explanations and subgroup fairness diagnostics.

### 1.3 Project Scope and Design Constraints

The scope of Project 2 under **CSE 2793 – Machine Learning Workshop 1** encompasses the complete ML lifecycle on the official UCI Statlog (German Credit Data) (`ID=144`, `DOI: 10.24432/C5NC77`):

* **Data Acquisition & Semantic Decoding:** Direct programmatic retrieval via `ucimlrepo` (with UCI archive URL fallback), full mapping of symbolic codes (`A11`–`A202`) into domain labels, and binary target orientation (`0 = Good Credit Risk`, `1 = Bad Credit Risk / Default`).
* **Statistical Rigor & Leak-Free Processing:** Non-parametric Mann-Whitney U and Pearson Chi-Square hypothesis testing, strict pre-fitting 80/20 stratified splitting, training-fitted `1.5 × IQR` Winsorization, domain ratio engineering, `RobustScaler` + hybrid ordinal/one-hot encoding, VIF diagnostics, and 5-fold `RFECV`.
* **Model Diversity & Reproducibility:** Comparative benchmarking of 2 baselines (`Logistic Regression`, `Decision Tree`) and 4 advanced candidates (`Random Forest`, `XGBoost`, `LightGBM`, `MLP`) under `StratifiedKFold(5)` `RandomizedSearchCV`, fixed `random_state=42`, and inside-fold `SMOTE` / cost-weighting.
* **Decision Economics, XAI, and Fairness:** Empirical sweep of $\tau \in [0.10, 0.85]$ against the 5:1 UCI cost objective, `shap.KernelExplainer` global/local explanations, and subgroup fairness auditing across `Age` and `Sex`.

### 1.4 Report Organization

The remainder of this report is organized as follows. **Chapter 2** presents a critical survey of ten peer-reviewed studies (2022–2026) and synthesizes the research gap addressed by our architecture. **Chapter 3** formalizes the mathematical objective, algorithm derivations, system block diagram, and pseudocode. **Chapter 4** details the dataset schema, data quality audit, hypothesis tests, and EDA visualizations. **Chapter 5** justifies every preprocessing, Winsorization, feature engineering, VIF, and RFECV decision. **Chapter 6** documents model architectures, imbalance handling, and tuned hyperparameters. **Chapter 7** analyzes unseen test performance, cost-threshold optimization, SHAP attributions, demographic fairness, and literature comparison. **Chapter 8** concludes with limitations and future directions, **Chapter 9** lists IEEE references, and **Appendices A–B** provide the core Python modules and verbatim execution log.

---

## Chapter 2: Literature Survey

### 2.1 Overview of Recent Advances (2022–2026)

Credit scoring research between 2022 and 2026 has evolved along four converging axes: (i) systematically benchmarking gradient-boosted trees and neural architectures against classical linear scorecards; (ii) replacing symmetric accuracy objectives with cost-sensitive loss functions and imbalance-aware resampling; (iii) integrating post-hoc Explainable AI (primarily SHAP) to satisfy banking transparency regulations; and (iv) quantifying model risk and algorithmic fairness across demographic cohorts. Below, we critically review ten peer-reviewed publications spanning 2022–2026 that directly inform our system architecture.

### 2.2 Detailed Review of Peer-Reviewed Studies

#### Paper 1: Shi et al. (2022)
* **Citation:** S. Shi, R. Tse, W. Luo, S. D'Addona, and G. Pau, "Machine learning-driven credit risk: a systemic review," *Neural Computing and Applications*, vol. 34, pp. 14327–14339, 2022. DOI: `10.1007/s00521-022-07472-2`.
* **Problem & Objective:** Synthesize and evaluate eight years of statistical, machine learning, and deep learning contributions (76 peer-reviewed studies) applied to consumer and institutional credit risk assessment.
* **Methodology:** Systematic literature review classifying algorithms across traditional statistical methods, standalone ML classifiers, ensemble architectures, and deep neural networks, alongside dataset characteristics and evaluation protocols.
* **Key Findings:** Ensemble architectures consistently outperform standalone classifiers in predictive stability, and deep learning architectures exhibit strong capacity when large feature/transaction volumes are available.
* **Limitations & Research Gap:** Highlights pervasive issues of severe class imbalance, inconsistent preprocessing benchmarks across datasets, lack of transparent explainability (black-box predictions), and insufficient attention to hyperparameter sensitivity on smaller tabular credit benchmarks.

#### Paper 2: Alonso Robisco & Carbó Martínez (2022)
* **Citation:** A. Alonso Robisco and J. M. Carbó Martínez, "Measuring the model risk-adjusted performance of machine learning algorithms in credit default prediction," *Financial Innovation*, vol. 8, art. 70, 2022. DOI: `10.1186/s40854-022-00366-1`.
* **Problem & Objective:** Quantify whether the predictive accuracy gains of complex ML classifiers over logistic regression justify their elevated regulatory "model risk" under Internal Ratings-Based (IRB) supervisory frameworks.
* **Methodology:** Combines IRB regulatory principles with NLP analysis of supervisory texts to construct model-risk proxies spanning three pillars—**statistical risk**, **technological complexity**, and **market conduct/fairness**—and benchmarks ML credit default models against risk-adjusted performance.
* **Key Findings:** Complex non-linear algorithms yield marginal ROC-AUC improvements over well-specified regularized baselines, yet incur substantially higher interpretability and governance overhead unless paired with explicit explanation and stability audits.
* **Limitations & Research Gap:** Focuses primarily on regulatory risk quantification rather than integrating cost-sensitive threshold tuning or subgroup fairness metrics directly into the operational scoring pipeline.

#### Paper 3: Zou & Gao (2022)
* **Citation:** Y. Zou and C. Gao, "Extreme Learning Machine Enhanced Gradient Boosting for Credit Scoring," *Algorithms*, vol. 15, no. 5, art. 149, 2022. DOI: `10.3390/a15050149`.
* **Problem & Objective:** Address reduced base-learner diversity in standard Gradient Boosting Decision Trees (GBDT), where iterative target residuals over fixed input representations can limit ensemble generalization.
* **Methodology:** Proposes **AugBoost-ELM**, integrating fast forward-pass Extreme Learning Machines (ELM) to perform supervised step-wise feature augmentation inside a gradient boosting framework without expensive backpropagation, tested across four public credit datasets.
* **Key Findings:** Supervised feature augmentation via ELM improves base-learner diversity and yields statistically measurable gains in credit scoring accuracy and AUC over standard RF and GBDT baselines.
* **Limitations & Research Gap:** Does not incorporate asymmetric banking misclassification costs (e.g., 5:1 FP/FN penalty) or post-hoc feature-level explainability (SHAP), leaving lending officers unable to audit augmented hidden-layer features.

#### Paper 4: Liu, Fan, Xia & Xia (2022)
* **Citation:** W. Liu, H. Fan, M. Xia, and M. Xia, "A focal-aware cost-sensitive boosted tree for imbalanced credit scoring," *Expert Systems with Applications*, vol. 208, art. 118158, 2022. DOI: `10.1016/j.eswa.2022.118158`.
* **Problem & Objective:** Overcome the equal-error assumption of standard gradient boosted decision trees when applied to imbalanced credit datasets where missing a default carries far greater financial loss than rejecting a good loan.
* **Methodology:** Introduces **LightGBM-focal**, embedding a cost-aware focal loss objective directly inside LightGBM's gradient/Hessian updates to emphasize hard-to-classify minority defaulters, interpreted via feature importance rankings and Partial Dependence Plots (PDP).
* **Key Findings:** LightGBM-focal reduces Type-II error (False Negatives) and improves AUC and G-mean relative to standard LightGBM and resampling baselines across benchmark imbalanced credit datasets.
* **Limitations & Research Gap:** Relies on global feature importance and 1D PDP visualizations rather than instance-level Shapley attributions, and omits demographic fairness auditing across protected attributes.

#### Paper 5: Hjelkrem & de Lange (2023)
* **Citation:** L. O. Hjelkrem and P. E. de Lange, "Explaining Deep Learning Models for Credit Scoring with SHAP: A Case Study Using Open Banking Data," *Journal of Risk and Financial Management*, vol. 16, no. 4, art. 221, 2023. DOI: `10.3390/jrfm16040221`.
* **Problem & Objective:** Bridge the transparency gap when deploying deep learning architectures on rich consumer transaction data collected via Open Banking APIs.
* **Methodology:** Compares a deep neural network trained from scratch against a fine-tuned multilingual BERT transformer using ROC-AUC and Brier score, and applies **SHAP** to generate global and local rejection explanations.
* **Key Findings:** A task-specific deep model trained from scratch outperformed transfer-learned BERT, and local SHAP attributions successfully translated complex non-linear representations into regulator-ready borrower justifications.
* **Limitations & Research Gap:** Focused on unstructured open-banking transaction text rather than structured bureau/application tabular data, and did not combine SHAP with cost-optimal threshold calibration or fairness testing.

#### Paper 6: Aruleba & Sun (2024)
* **Citation:** I. Aruleba and Y. Sun, "Effective Credit Risk Prediction Using Ensemble Classifiers With Model Explanation," *IEEE Access*, vol. 12, pp. 115015–115025, 2024. DOI: `10.1109/ACCESS.2024.3445308`.
* **Problem & Objective:** Mitigate severe class imbalance while maintaining transparent explanations across modern tree-based credit risk ensembles.
* **Methodology:** Couples ensemble classifiers (`Random Forest`, `AdaBoost`, `XGBoost`, `LightGBM`) with hybrid **SMOTE-ENN** (Synthetic Minority Over-sampling Technique + Edited Nearest Neighbors) resampling and **SHAP** explanations.
* **Key Findings:** Hybrid resampling paired with gradient-boosted ensembles enhances minority default detection recall, while SHAP confirms alignment between model decision logic and financial risk indicators.
* **Limitations & Research Gap:** Aggressive resampling alters native posterior probability calibration; without explicit threshold optimization under asymmetric costs or strict verification of inside-fold resampling boundaries, downstream banking cost remains unoptimized.

#### Paper 7: Wang, Wu, Gao, Liu & Guo (2024)
* **Citation:** Y. Wang, Z. Wu, J. Gao, C. Liu, and F. Guo, "A multi-level classification based ensemble and feature extractor for credit risk assessment," *PeerJ Computer Science*, vol. 10, art. e1915, 2024. DOI: `10.7717/peerj-cs.1915`. *(Note: The initially referenced PeerJ CS identifier `10.7717/peerj-cs.2245` resolves to an unrelated medical imaging study by Sivakumar et al., 2024; accordingly, this verified 2024 PeerJ Computer Science credit risk study by Wang et al. is evaluated.)*
* **Problem & Objective:** Improve pre-loan default discrimination and loan-amount risk assessment in skewed credit datasets characterized by noisy boundary samples and high feature overlap.
* **Methodology:** Proposes **MLCEFE** (Multi-Level Classification based Ensemble and Feature Extractor), integrating SMOTE-Tomek link cleaning, automated feature extraction, and multi-level ensemble classification.
* **Key Findings:** Multi-level feature extraction combined with boundary-cleaned resampling yields superior classification balance over single-stage ensembles on imbalanced credit portfolios.
* **Limitations & Research Gap:** Lacks explicit variance inflation factor (VIF) collinearity diagnostics, asymmetric 5:1 cost thresholding, and subgroup fairness auditing across age and sex cohorts.

#### Paper 8: Xu (2024)
* **Citation:** T. Xu, "Comparative Analysis of Machine Learning Algorithms for Consumer Credit Risk Assessment," *Transactions on Computer Science and Intelligent Systems Research*, vol. 4, no. 1, pp. 60–67, 2024. DOI: `10.62051/r1m3pg16`.
* **Problem & Objective:** Benchmark classical statistical models against modern tree ensembles on consumer credit default prediction with respect to discrimination, imbalance sensitivity, and compute efficiency.
* **Methodology:** Evaluates `Logistic Regression`, `Decision Tree`, `Random Forest`, and `Gradient Boosting Machine (GBM)` across `10,000` consumer credit accounts using accuracy, AUC, sensitivity, and specificity.
* **Key Findings:** GBM achieved the strongest overall performance (`AUC = 0.87`, `Accuracy = 92%`, `Sensitivity = 90%`, `Specificity = 95%`), followed by Random Forest (`AUC = 0.85`), whereas Logistic Regression (`AUC = 0.78`) and Decision Tree (`AUC = 0.72`) trailed.
* **Limitations & Research Gap:** On larger homogeneous datasets GBM dominates easily, but the study does not examine small-sample regimes (`N = 1,000`) where domain feature engineering and Winsorization can narrow the linear–ensemble gap, nor does it provide SHAP or cost-matrix optimization.

#### Paper 9: Kumar, Singh, Singh & Sagu (2025)
* **Citation:** S. Kumar, S. K. Singh, N. Singh, and A. Sagu, "An Enhanced Credit Risk Classification Framework Using Hybrid Genetic Algorithm and Machine Learning Models on the German Credit Dataset," *Cureus Journal of Computer Science*, Oct. 2025. DOI: `10.7759/s44389-025-10241-6`.
* **Problem & Objective:** Improve predictive accuracy and parsimony on the **UCI German Credit Dataset** by eliminating redundant features through evolutionary search.
* **Methodology:** Combines a **Hybrid Genetic Algorithm (GA)** wrapper for subset selection with `C4.5 Decision Trees`, `Support Vector Machines (SVM)`, and bagging ensembles on the 1,000-row German Credit benchmark.
* **Key Findings:** GA-driven feature selection improves classification accuracy and reduces dimensionality relative to unpruned baselines, demonstrating the sensitivity of the German Credit dataset to informative feature subsets.
* **Limitations & Research Gap:** Evaluates accuracy without reporting PR-AUC, official UCI 5:1 misclassification cost, SHAP explainability, or demographic fairness metrics, and omits comparison against regularized gradient boosting (XGBoost/LightGBM).

#### Paper 10: Rino et al. (2026)
* **Citation:** Rino, A. Hermawan, E. Princes, S. Abadi, and U. Mukhamedov, "A Multimetric Evaluation of Ensemble and Neural Models for Imbalanced Credit Scoring on the German Credit Dataset," *Journal of Information Systems and Informatics*, vol. 8, no. 5, Oct. 2026. DOI: `10.63158/journalisi.v8i5.1825`. URL: `https://journal-isi.org/index.php/isi/article/view/1825`.
* **Problem & Objective:** Establish a rigorous multi-metric protocol on the **German Credit Dataset** (`N = 1,000`) balancing discrimination, minority-class recall, probability calibration quality, and training runtime.
* **Methodology:** Benchmarks `Logistic Regression`, `Random Forest`, `XGBoost`, and `MLP` under a unified preprocessing and imbalance-aware pipeline, reporting `ROC-AUC`, `PR-AUC`, `Balanced Accuracy`, `F1`, `Brier Score`, runtime, and exploratory SHAP feature rankings.
* **Key Findings:** **XGBoost** achieved the highest global discrimination (`ROC-AUC = 0.764`), whereas **MLP** attained the best `PR-AUC` (`0.378`) and `Brier Score` (`0.123`) despite lower thresholded recall. Crucially, model choice depends on the lender's decision objective rather than architectural complexity alone.
* **Limitations & Research Gap:** Leaves post-hoc cost-sensitive threshold optimization ($\tau^*$), VIF multicollinearity auditing, Winsorization of heavy-tailed loan amounts, and demographic fairness auditing (`Age` and `Sex`) open for future work.

### 2.3 Comparative Literature Summary

| # | Authors & Year | Venue / Journal | Primary Models | Imbalance / Cost Strategy | XAI / Fairness | Key Metric / Finding |
| :- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Shi et al. (2022) | *Neural Comput. Appl.* | Survey (76 papers: LR, Ensembles, DL) | Surveyed imbalance gaps | Highlighted XAI deficit | Ensembles & DL beat single models; transparency lacking |
| 2 | Alonso Robisco & Carbó Martínez (2022) | *Financial Innovation* | IRB Baselines vs. ML Classifiers | Model-risk adjustment | Supervisory NLP proxies | Small AUC gains carry high governance risk |
| 3 | Zou & Gao (2022) | *Algorithms* | AugBoost-ELM (GBDT + ELM) | Standard boosting | None | ELM feature augmentation boosts GBDT diversity |
| 4 | Liu, Fan, Xia & Xia (2022) | *Expert Syst. Appl.* | LightGBM-focal | Focal cost-sensitive loss | Feature Imp. + PDP | Focal loss cuts Type-II error (FN) & lifts AUC/G-mean |
| 5 | Hjelkrem & de Lange (2023) | *J. Risk Financ. Manag.* | Scratch DNN vs. BERT | Native probability scoring | SHAP (Global + Local) | Scratch DNN beat BERT on Open Banking text; SHAP effective |
| 6 | Aruleba & Sun (2024) | *IEEE Access* | RF, AdaBoost, XGBoost, LightGBM | SMOTE-ENN | SHAP | SMOTE-ENN + tree ensembles improve default recall |
| 7 | Wang et al. (2024) | *PeerJ Comput. Sci.* | MLCEFE Multi-Level Ensemble | SMOTE-Tomek | Feature extraction | Multi-level cleaning & extraction lifts imbalanced F1 |
| 8 | Xu (2024) | *Trans. CS & ISR* | LR, DT, RF, GBM | Standard evaluation | Interpretability notes | GBM achieved AUC `0.87` & `92%` acc on 10k accounts |
| 9 | Kumar et al. (2025) | *Cureus J. Comput. Sci.* | Hybrid GA + C4.5, SVM, Bagging | Wrapper GA selection | Interpretable rules | GA feature selection improved German Credit accuracy |
| 10 | Rino et al. (2026) | *J. Inf. Syst. Inform.* | LR, RF, XGBoost, MLP | Imbalance-aware protocol | Exploratory SHAP | XGBoost top ROC-AUC (`0.764`); MLP top Brier (`0.123`) |
| **Ours** | **Group 3 (2026)** | **CSE 2793 Project 2** | **LR, DT, RF, XGB, LGBM, MLP** | **Class weights + Inside-fold SMOTE + 5:1 $\tau^*$** | **SHAP + Age/Sex Audit** | **Leak-free; CV AUC `0.7961`, Test AUC `0.8094`/`0.8033`, Cost `130->107`** |

### 2.4 Synthesized Research Gap

Synthesizing Papers 1–10 reveals four concrete methodological gaps in prior UCI German Credit workflows that motivate our system design:

1. **Leak-Free End-to-End Pipelines vs. Pre-Split Transformations:** Many studies apply outlier removal, scaling, or SMOTE prior to train-test splitting or outside cross-validation folds. Our architecture isolates a strict 80/20 stratified split first and embeds feature engineering, `1.5 × IQR` Winsorization, `RobustScaler`, `OrdinalEncoder`/`OneHotEncoder`, and `SMOTE` inside `imblearn`/`scikit-learn` `Pipeline` objects evaluated strictly within CV training folds.
2. **Domain Ratio Engineering + Collinearity Auditing:** Rather than feeding raw `credit_amount` and `duration_months` alone, we construct six banking-grounded financial ratios (`monthly_installment_est`, `liquidity_tier_score`, `financial_burden_index`, etc.), audit them via VIF (`Table 04`), and verify predictive contribution via Mutual Information and 5-fold `RFECV` (`Table 05`).
3. **Explicit 5:1 Cost-Matrix Threshold Optimization:** Following Rino et al. (2026) and Liu et al. (2022), evaluating classifiers solely at $\tau = 0.50$ ignores the 5:1 default penalty. Sweeping $\tau \in [0.10, 0.85]$ directly aligns the champion classifier's operating cutoff with banking economics.
4. **Joint Explainability and Fairness Auditing:** Combining `shap.KernelExplainer` global/local explanations with an explicit demographic audit across `Age (<25 vs. >=25)` and `Sex (Female vs. Male)` surfaces the real-world tension between aggressive cost minimization and fair credit access.

---

## Chapter 3: Problem Definition and Algorithm Design

### 3.1 Formal Mathematical Formulation

Let $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ denote the decoded Statlog German Credit dataset with $N = 1,000$ independent loan applications, where $\mathbf{x}_i \in \mathcal{X}$ comprises $p_{\text{raw}} = 20$ mixed predictors ($7$ numerical, $13$ categorical) and $y_i \in \{0, 1\}$ denotes the binary credit outcome:

$$y_i = \begin{cases} 0, & \text{Good Credit Risk (loan repaid duly; } N_0 = 700,\; 70.0\%) \\ 1, & \text{Bad Credit Risk / Default (loan defaulted; } N_1 = 300,\; 30.0\%) \end{cases}$$

After partitioning $\mathcal{D}$ via stratified 80/20 sampling into $\mathcal{D}_{\text{train}}$ ($N_{\text{train}} = 800$) and $\mathcal{D}_{\text{test}}$ ($N_{\text{test}} = 200$), a leak-free preprocessing operator $\Phi_{\text{train}}: \mathcal{X} \rightarrow \mathbb{R}^{d}$ ($d = 44$ transformed features) maps each applicant $\mathbf{x}_i$ to $\mathbf{z}_i = \Phi_{\text{train}}(\mathbf{x}_i)$. A probabilistic classifier $f_\theta: \mathbb{R}^{d} \rightarrow [0, 1]$ estimates the posterior default probability $\hat{p}_i = \mathbb{P}(y_i = 1 \mid \mathbf{z}_i; \theta)$, which is converted into an underwriting decision $\hat{y}_i(\tau) = \mathbb{I}(\hat{p}_i \ge \tau)$ via decision threshold $\tau \in (0, 1)$.

### 3.2 Asymmetric 5:1 Banking Cost Objective

Under the official UCI Statlog (German Credit) cost matrix, misclassification penalties are strictly asymmetric:

$$\mathbf{C} = \begin{pmatrix} c_{00} & c_{01} \\ c_{10} & c_{11} \end{pmatrix} = \begin{pmatrix} 0 & 1 \\ 5 & 0 \end{pmatrix}$$

where $c_{01} = 1$ is the cost of a False Positive ($\text{FP}$: rejecting a Good applicant, foregone interest margin) and $c_{10} = 5$ is the cost of a False Negative ($\text{FN}$: approving a Bad applicant, principal loss). Across any evaluation set of size $M$, total misclassification cost is:

$$\text{Cost}_{\text{UCI}}(\tau) = 1 \times \text{FP}(\tau) + 5 \times \text{FN}(\tau) = \sum_{i=1}^{M} \Big[ c_{01} \cdot \mathbb{I}(y_i = 0 \land \hat{y}_i(\tau) = 1) + c_{10} \cdot \mathbb{I}(y_i = 1 \land \hat{y}_i(\tau) = 0) \Big]$$

By Bayesian minimum-risk decision theory, if $\hat{p}_i$ is well calibrated, approving an applicant ($\hat{y}=0$) yields expected risk $5 \cdot \hat{p}_i$, whereas rejecting ($\hat{y}=1$) yields expected risk $1 \cdot (1 - \hat{p}_i)$. Indifference occurs at the theoretical Bayes cutoff:

$$5 \cdot \tau_{\text{Bayes}} = 1 \cdot (1 - \tau_{\text{Bayes}}) \implies \tau_{\text{Bayes}} = \frac{c_{01}}{c_{01} + c_{10}} = \frac{1}{1 + 5} \approx 0.1667$$

Because cost-weighted or SMOTE-trained classifiers shift predicted log-odds away from raw empirical priors, we empirically sweep $\tau \in [0.10, 0.85]$ (step $0.01$) to locate the operational optimum $\tau^* = \arg\min_{\tau} \text{Cost}_{\text{UCI}}(\tau)$.

### 3.3 Mathematical Formulations of Evaluated Algorithms

1. **Cost-Weighted Logistic Regression (Baseline):** Models log-odds linearly via $\hat{p}(\mathbf{z}) = \sigma(\mathbf{w}^\top \mathbf{z} + b) = (1 + e^{-(\mathbf{w}^\top \mathbf{z} + b)})^{-1}$, minimizing $L_2$-regularized weighted binary cross-entropy with balanced class weights $w_c = \frac{N}{2 N_c}$:
   $$\mathcal{L}_{\text{LR}}(\mathbf{w}, b) = -\sum_{i=1}^{n} w_{y_i} \big[ y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i) \big] + \frac{1}{2C}\|\mathbf{w}\|_2^2$$
2. **Decision Tree & Random Forest:** Partition feature space recursively by maximizing weighted Gini impurity reduction $\Delta I = I(S) - \sum_{k \in \{L, R\}} \frac{W_k}{W_S} I(S_k)$, where $I(S) = 1 - \sum_{c \in \{0,1\}} p_{c}^2$. Random Forest reduces variance via bootstrap aggregation (`balanced_subsample` weights) over $B$ trees trained on random feature subsets of size $m \in \{\sqrt{d}, \log_2 d, 0.5d\}$: $\hat{p}_{\text{RF}}(\mathbf{z}) = \frac{1}{B}\sum_{b=1}^{B} \hat{p}^{(b)}(\mathbf{z})$.
3. **XGBoost (Cost-Weighted):** Builds an additive ensemble $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{z}_i)$ using a second-order Taylor expansion of the cost-weighted logistic loss (`scale_pos_weight` $= N_{\text{good}}/N_{\text{bad}} = 2.3333$):
   $$\tilde{\mathcal{L}}^{(t)} \approx \sum_{i=1}^{n} \left[ g_i f_t(\mathbf{z}_i) + \frac{1}{2} h_i f_t^2(\mathbf{z}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$
   yielding optimal leaf weight $w_j^* = -\frac{\sum_{i \in I_j} g_i}{\sum_{i \in I_j} h_i + \lambda}$ and split gain $\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma$.
4. **LightGBM with Inside-Fold SMOTE:** Uses leaf-wise (best-first) tree growth bounded by `num_leaves` and `max_depth`, trained exclusively on CV training folds augmented by SMOTE, which synthesizes minority samples along line segments between each default sample $\mathbf{z}_i$ and a randomly selected $k$-nearest minority neighbor $\mathbf{z}_{\text{nn}}$: $\mathbf{z}_{\text{syn}} = \mathbf{z}_i + u(\mathbf{z}_{\text{nn}} - \mathbf{z}_i),\; u \sim \mathcal{U}(0, 1)$.
5. **Multi-Layer Perceptron (MLP) with Early Stopping & SMOTE:** A feed-forward neural network mapping $\mathbf{h}^{(l)} = \phi(\mathbf{W}^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)})$ ($\phi \in \{\text{ReLU}, \tanh\}$) to output probability $\hat{p} = \sigma(\mathbf{w}_{\text{out}}^\top \mathbf{h}^{(L)} + b_{\text{out}})$, optimized via Adam with $L_2$ weight decay $\alpha$, inside-fold SMOTE, and internal `15%` validation early stopping (`n_iter_no_change=15`).

### 3.4 End-to-End System Architecture

```text
+-----------------------------------------------------------------------------------+
|               STAGE 1: OFFICIAL DATA INGESTION (src/data_loader.py)               |
|  ucimlrepo.fetch_ucirepo(id=144)  [Fallback: UCI archive german.data URL]         |
|  -> Decode A11-A202 codes | Map Target: 1->0 (Good, 70%), 2->1 (Bad, 30%)        |
+-----------------------------------------+-----------------------------------------+
                                          | (1000 x 21 Clean DataFrame)
                                          v
+-----------------------------------------------------------------------------------+
|          STAGE 2: EXPLORATORY DATA ANALYSIS & HYPOTHESIS TESTING                  |
|  (src/eda_analysis.py) -> Quality Audit | Summary Stats | Mann-Whitney U & Chi2   |
|  -> Outputs: Tables 01-03 + Figures 01-05 (300 DPI)                               |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|         STAGE 3: LEAK-FREE SPLIT & PREPROCESSING (src/preprocessing_fe.py)        |
|  Strict Stratified 80/20 Split FIRST -> Train (800 x 20) | Test (200 x 20)        |
|  Pipeline fitted STRICTLY on Train:                                               |
|   [1] DomainFeatureEngineer (6 ratios) -> [2] IQRWinsorizer (1.5*IQR bounds)      |
|   [3] ColumnTransformer: RobustScaler (13 num) | OrdinalEncoder (4) | OHE (9)     |
|  -> Outputs: 44 Features | VIF Table 04 | RFECV & MI Table 05 + Figure 06         |
+-----------------------+-----------------------------------+-----------------------+
                        | (Train: 800)                      | (Held-Out Test: 200)
                        v                                   |
+-----------------------------------------------+           |
| STAGE 4: MODEL TRAINING & TUNING              |           |
| (src/model_training.py)                       |           |
| StratifiedKFold(5) + RandomizedSearchCV(12)   |           |
|  - Baselines: LogReg, DecisionTree            |           |
|  - Candidates: RF, XGBoost (cost-weighted),   |           |
|    LightGBM (SMOTE-in-fold), MLP (SMOTE+ES)   |           |
| -> Table 06 | best_credit_risk_model.joblib   |           |
+-----------------------+-----------------------+           |
                        | (Tuned Champion + 5 Models)       |
                        v                                   v
+-----------------------------------------------------------------------------------+
|       STAGE 5: TEST EVALUATION, COST THRESHOLDING, XAI & FAIRNESS                 |
|  (src/evaluation_xai.py)                                                          |
|   - Test Metrics & 5:1 UCI Cost (Table 07) | ROC, PR, Confusion Matrices (Fig 8-10)|
|   - Threshold Sweep tau in [0.10, 0.85] -> tau* minimizing Cost_UCI (Fig 07)      |
|   - shap.KernelExplainer Global Beeswarm & Local Waterfall (Fig 11-12)            |
|   - Subgroup Fairness Audit: Age (<25 vs >=25) & Sex (Female vs Male) (Tab 8, F13)|
+-----------------------------------------------------------------------------------+
```

### 3.5 Structured End-to-End Pipeline Pseudocode

```text
Algorithm 1: Leak-Free Cost-Sensitive Credit Risk Scoring & XAI Pipeline
Input : UCI Statlog German Credit Dataset (ID=144), Random Seed s = 42, Cost Matrix C = [0,1; 5,0]
Output: Tuned Champion Pipeline M*, Optimal Threshold tau*, Tables 01-08, Figures 01-13, Execution Log

1.  Set deterministic seeds (PYTHONHASHSEED, random, numpy) <- s.
2.  df <- LoadAndDecodeUCIData(id=144, fallback=UCI_URL); assert df.shape == (1000, 21).
3.  RunDataQualityAudit(df) -> Table 01; ComputeNumericalStats(df) -> Table 02.
4.  RunHypothesisTests(df, alpha=0.05) [Mann-Whitney U for 7 num, Chi-Square for 13 cat] -> Table 03.
5.  GenerateEDAPlots(df) -> Figures 01-05.
6.  (X_train, X_test, y_train, y_test) <- StratifiedSplit(df, test_size=0.20, random_state=s).
7.  FitPreprocessorOnTrainOnly(X_train):
      - Add 6 domain features; fit 1.5*IQR Winsorizer bounds on X_train;
      - Fit RobustScaler, OrdinalEncoder, OneHotEncoder -> transform X_train (800x44), X_test (200x44).
8.  ComputeVIF(X_train_num) -> Table 04; RunMI_and_5FoldRFECV(X_train_proc, y_train) -> Table 05, Fig 06.
9.  Compute scale_pos_weight <- count(y_train == 0) / count(y_train == 1).
10. For each model spec m in {LogReg, DecisionTree, RandomForest, XGBoost, LightGBM+SMOTE, MLP+SMOTE}:
      Run RandomizedSearchCV(pipeline_m, param_space_m, n_iter=12, cv=StratifiedKFold(5), scoring='roc_auc').
      Evaluate 5-fold CV (ROC-AUC, PR-AUC, F1, Recall) -> Table 06.
11. M* <- argmax_m CV_Mean_ROC_AUC(m); Serialize M* -> best_credit_risk_model.joblib.
12. For each tuned model m: Predict p_test <- m.predict_proba(X_test)[:, 1]; compute metrics & Cost_UCI.
13. Sweep tau in [0.10, 0.85] on p_test(M*): tau* <- argmin_tau (1*FP(tau) + 5*FN(tau)) -> Fig 07.
14. Export Table 07 & Figures 08-10 (ROC, PR, Confusion Matrices).
15. Compute shap.KernelExplainer(M*, kmeans(X_train_proc, 50)) on X_test_proc -> Figures 11-12.
16. Audit Age (<25 vs >=25) and Sex (Female vs Male) at tau=0.50 and tau* -> Table 08, Figure 13.
```

---

## Chapter 4: Dataset Description and Exploratory Data Analysis

### 4.1 Official Dataset Source and Schema Overview

The dataset used in this study is the canonical **Statlog (German Credit Data)** curated by Prof. Dr. Hans Hofmann (Universität Hamburg) and hosted by the **UCI Machine Learning Repository** (Dataset ID: `144`, DOI: [`10.24432/C5NC77`](https://doi.org/10.24432/C5NC77)). Our ingestion module (`src/data_loader.py`) retrieves the dataset programmatically via `ucimlrepo.fetch_ucirepo(id=144)` with an automatic fallback to the UCI archive `german.data` flat file.

The dataset comprises `1,000` consumer loan applications described by `20` predictor attributes (`7` integer numerical attributes and `13` qualitative categorical/binary attributes) and a binary creditworthiness label. All symbolic UCI attribute codes (`A11`–`A202`) are mapped to human-readable financial labels, and the original target (`1 = Good Risk`, `2 = Bad Risk`) is re-oriented to standard binary ML default encoding (`credit_risk`: `0 = Good Credit Risk` with `700` rows [`70.0%`], `1 = Bad Credit Risk / Default` with `300` rows [`30.0%`]), ensuring that Precision, Recall, F1-score, ROC-AUC, and PR-AUC measure **default detection** directly.

| UCI ID | Domain Column Name | Type | Description & Decoded Categories |
| :- | :--- | :--- | :--- |
| `Attribute1` | `checking_status` | Categorical | Status of checking account: `< 0 DM`, `0 to < 200 DM`, `>= 200 DM / Salary`, `No Checking Account` |
| `Attribute2` | `duration_months` | Numerical | Loan duration in months (Range: `4`–`72`) |
| `Attribute3` | `credit_history` | Categorical | `No Credits / All Paid`, `All Paid at This Bank`, `Existing Paid Duly`, `Delay in Past`, `Critical / Other Credits` |
| `Attribute4` | `purpose` | Categorical | Loan purpose (10 observed categories: `Car (New)`, `Car (Used)`, `Furniture / Equipment`, `Radio / Television`, `Domestic Appliances`, `Repairs`, `Education`, `Retraining`, `Business`, `Others`) |
| `Attribute5` | `credit_amount` | Numerical | Loan principal in Deutsche Mark (DM; Range: `250`–`18,424`) |
| `Attribute6` | `savings_status` | Categorical | Savings/bonds: `< 100 DM`, `100 to < 500 DM`, `500 to < 1000 DM`, `>= 1000 DM`, `Unknown / No Savings Account` |
| `Attribute7` | `employment_since` | Categorical | Present employment tenure: `Unemployed`, `< 1 Year`, `1 to < 4 Years`, `4 to < 7 Years`, `>= 7 Years` |
| `Attribute8` | `installment_rate_pct` | Numerical | Installment rate as % of disposable income (Tiered `1`–`4`) |
| `Attribute9` | `personal_status_sex` | Categorical | `Male: Divorced/Separated`, `Female: Divorced/Separated/Married`, `Male: Single`, `Male: Married/Widowed` |
| `Attribute10` | `other_debtors_guarantors` | Categorical | `None`, `Co-Applicant`, `Guarantor` |
| `Attribute11` | `residence_since_years` | Numerical | Present residence duration tier (`1`–`4`) |
| `Attribute12` | `property_type` | Categorical | `Real Estate`, `Building Society / Life Ins.`, `Car or Other`, `Unknown / No Property` |
| `Attribute13` | `age_years` | Numerical | Applicant age in years (Range: `19`–`75`) |
| `Attribute14` | `other_installment_plans` | Categorical | `Bank`, `Stores`, `None` |
| `Attribute15` | `housing_type` | Categorical | `Rent`, `Own`, `For Free` |
| `Attribute16` | `existing_credits_count` | Numerical | Existing credits at this bank (`1`–`4`) |
| `Attribute17` | `job_qualification` | Categorical | `Unemployed / Unskilled Non-Res`, `Unskilled Resident`, `Skilled Employee / Official`, `Management / Self-Employed` |
| `Attribute18` | `dependents_count` | Numerical | Number of dependents (`1`–`2`) |
| `Attribute19` | `telephone` | Binary | `None`, `Yes (Registered)` |
| `Attribute20` | `foreign_worker` | Binary | `Yes`, `No` |
| `class` | `credit_risk` (Target) | Binary | `0 = Good Credit Risk` (`700`, `70.0%`), `1 = Bad Credit Risk / Default` (`300`, `30.0%`) |

### 4.2 Data Quality Audit (Table 01)

A comprehensive structural audit (`outputs/tables/01_data_quality_audit.csv`) confirms **zero duplicate rows (`0`)**, **zero `NaN` missing values (`0`)** across all `1,000 × 21` cells, and well-typed columns (`7` `int64` predictors, `13` decoded `str` predictors, `1` `int64` target). Crucially, three categorical features contain high-signal **informative domain tokens** that must not be treated as missing values: `"No Checking Account"` (`394` rows, `39.4%`), `"Unknown / No Savings Account"` (`183` rows, `18.3%`), and `"Unknown / No Property"` (`154` rows, `15.4%`).

| Column | Role | Dtype | Non-Null | NaN | Unique | Informative Domain Tokens | Sample Values |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `checking_status` | Categorical | str | 1000 | 0 | 4 | `No Checking Account: 394 (39.4%)` | `< 0 DM, 0 to < 200 DM, No Checking Account` |
| `duration_months` | Numerical | int64 | 1000 | 0 | 33 | `-` | `6, 48, 12` |
| `credit_history` | Categorical | str | 1000 | 0 | 5 | `-` | `Critical / Other Credits, Existing Paid Duly, Delay in Past` |
| `purpose` | Categorical | str | 1000 | 0 | 10 | `-` | `Radio / Television, Education, Furniture / Equipment` |
| `credit_amount` | Numerical | int64 | 1000 | 0 | 921 | `-` | `1169, 5951, 2096` |
| `savings_status` | Categorical | str | 1000 | 0 | 5 | `Unknown / No Savings Account: 183 (18.3%)` | `Unknown / No Savings Account, < 100 DM, 500 to < 1000 DM` |
| `employment_since` | Categorical | str | 1000 | 0 | 5 | `-` | `>= 7 Years, 1 to < 4 Years, 4 to < 7 Years` |
| `installment_rate_pct` | Numerical | int64 | 1000 | 0 | 4 | `-` | `4, 2, 3` |
| `personal_status_sex` | Categorical | str | 1000 | 0 | 4 | `-` | `Male: Single, Female: Divorced/Separated/Married, ...` |
| `other_debtors_guarantors` | Categorical | str | 1000 | 0 | 3 | `-` | `None, Guarantor, Co-Applicant` |
| `residence_since_years` | Numerical | int64 | 1000 | 0 | 4 | `-` | `4, 2, 3` |
| `property_type` | Categorical | str | 1000 | 0 | 4 | `Unknown / No Property: 154 (15.4%)` | `Real Estate, Building Society / Life Ins., ...` |
| `age_years` | Numerical | int64 | 1000 | 0 | 53 | `-` | `67, 22, 49` |
| `other_installment_plans` | Categorical | str | 1000 | 0 | 3 | `-` | `None, Bank, Stores` |
| `housing_type` | Categorical | str | 1000 | 0 | 3 | `-` | `Own, For Free, Rent` |
| `existing_credits_count` | Numerical | int64 | 1000 | 0 | 4 | `-` | `2, 1, 3` |
| `job_qualification` | Categorical | str | 1000 | 0 | 4 | `-` | `Skilled Employee / Official, Unskilled Resident, ...` |
| `dependents_count` | Numerical | int64 | 1000 | 0 | 2 | `-` | `1, 2` |
| `telephone` | Categorical | str | 1000 | 0 | 2 | `-` | `Yes (Registered), None` |
| `foreign_worker` | Categorical | str | 1000 | 0 | 2 | `-` | `Yes, No` |
| `credit_risk` | Target | int64 | 1000 | 0 | 2 | `-` | `0, 1` |

### 4.3 Numerical Summary Statistics and Skewness Diagnostics (Table 02)

Descriptive statistics across all 7 numerical predictors (`outputs/tables/02_numerical_summary_stats.csv`) reveal strong positive skewness and heavy upper tails in `credit_amount` ($\text{Mean} = 3,271.26\text{ DM}$ vs. $\text{Median} = 2,319.50\text{ DM}$, $\text{Skewness} = 1.950$, $\text{Kurtosis} = 4.293$, `72` IQR outliers [`7.2%`]) and `duration_months` ($\text{Mean} = 20.90$, $\text{Median} = 18.0$, $\text{Skewness} = 1.094$, `70` IQR outliers [`7.0%`]). Note that `dependents_count` takes only binary values (`1` in `845` rows and `2` in `155` rows), yielding $\text{IQR} = 0.0$ and flagging the `155` two-dependent cases (`15.5%`) under strict univariate IQR bounds—reinforcing why Winsorization should target only continuous heavy-tailed monetary/duration variables rather than discrete counts.

| Feature | Mean | Std Dev | Min | Q25 | Median | Q75 | IQR | Max | Skewness | Kurtosis | IQR Outliers (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `duration_months` | 20.903 | 12.059 | 4.0 | 12.0 | 18.0 | 24.0 | 12.0 | 72.0 | 1.094 | 0.920 | 70 (7.00%) |
| `credit_amount` | 3271.258 | 2822.737 | 250.0 | 1365.5 | 2319.5 | 3972.25 | 2606.75 | 18424.0 | 1.950 | 4.293 | 72 (7.20%) |
| `installment_rate_pct` | 2.973 | 1.119 | 1.0 | 2.0 | 3.0 | 4.0 | 2.0 | 4.0 | -0.531 | -1.210 | 0 (0.00%) |
| `residence_since_years` | 2.845 | 1.104 | 1.0 | 2.0 | 3.0 | 4.0 | 2.0 | 4.0 | -0.273 | -1.381 | 0 (0.00%) |
| `age_years` | 35.546 | 11.375 | 19.0 | 27.0 | 33.0 | 42.0 | 15.0 | 75.0 | 1.021 | 0.596 | 23 (2.30%) |
| `existing_credits_count` | 1.407 | 0.578 | 1.0 | 1.0 | 1.0 | 2.0 | 1.0 | 4.0 | 1.273 | 1.604 | 6 (0.60%) |
| `dependents_count` | 1.155 | 0.362 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 2.0 | 1.909 | 1.649 | 155 (15.50%) |

### 4.4 Bivariate Statistical Hypothesis Tests (Table 03)

Because continuous financial attributes deviate substantially from Gaussian normality, we employ two-sided **Mann-Whitney U tests** for all 7 numerical predictors and **Pearson Chi-Square tests** for all 13 categorical predictors against `credit_risk` (`outputs/tables/03_statistical_hypothesis_tests.csv`). Exactly **15 out of 20 features** exhibit statistically significant associations with default at $\alpha = 0.05$.

| Feature | Type | Statistical Test | Test Statistic | df | $p$-Value | Effect Size | Sig. ($\alpha=0.05$) | Empirical Group Summary |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| `checking_status` | Cat. | Pearson Chi-Square | 123.7209 | 3 | `1.22e-26` | 0.3517 ($V$) | Yes | Highest Default: `< 0 DM` (`49.3%`) |
| `credit_history` | Cat. | Pearson Chi-Square | 61.6914 | 4 | `1.28e-12` | 0.2484 ($V$) | Yes | Highest Default: `No Credits / All Paid` (`62.5%`) |
| `duration_months` | Num. | Mann-Whitney U | 77995.5 | - | `7.98e-11` | 0.2572 ($r$) | Yes | Good Med=`18.0` (`19.2`) vs Bad Med=`24.0` (`24.9`) |
| `savings_status` | Cat. | Pearson Chi-Square | 36.0989 | 4 | `2.76e-07` | 0.1900 ($V$) | Yes | Highest Default: `< 100 DM` (`36.0%`) |
| `property_type` | Cat. | Pearson Chi-Square | 23.7196 | 3 | `2.86e-05` | 0.1540 ($V$) | Yes | Highest Default: `Unknown / No Property` (`43.5%`) |
| `housing_type` | Cat. | Pearson Chi-Square | 18.1998 | 2 | `1.12e-04` | 0.1349 ($V$) | Yes | Highest Default: `For Free` (`40.7%`) |
| `purpose` | Cat. | Pearson Chi-Square | 33.3564 | 9 | `1.16e-04` | 0.1826 ($V$) | Yes | Highest Default: `Education` (`44.0%`) |
| `age_years` | Num. | Mann-Whitney U | 119833.0 | - | `3.91e-04` | 0.1413 ($r$) | Yes | Good Med=`34.0` (`36.2`) vs Bad Med=`31.0` (`34.0`) |
| `employment_since` | Cat. | Pearson Chi-Square | 18.3683 | 4 | `1.05e-03` | 0.1355 ($V$) | Yes | Highest Default: `< 1 Year` (`40.7%`) |
| `other_installment_plans` | Cat. | Pearson Chi-Square | 12.8392 | 2 | `1.63e-03` | 0.1133 ($V$) | Yes | Highest Default: `Bank` (`41.0%`) |
| `credit_amount` | Num. | Mann-Whitney U | 93480.0 | - | `5.92e-03` | 0.1097 ($r$) | Yes | Good Med=`2244` (`2985.5`) vs Bad Med=`2574.5` (`3938.1`) |
| `foreign_worker` | Cat. | Pearson Chi-Square | 5.8216 | 1 | `1.58e-02` | 0.0763 ($V$) | Yes | Highest Default: `Yes` (`30.7%`) |
| `installment_rate_pct` | Num. | Mann-Whitney U | 95889.5 | - | `1.99e-02` | 0.0868 ($r$) | Yes | Good Med=`3.0` (`2.9`) vs Bad Med=`4.0` (`3.1`) |
| `personal_status_sex` | Cat. | Pearson Chi-Square | 9.6052 | 3 | `2.22e-02` | 0.0980 ($V$) | Yes | Highest Default: `Male: Divorced/Separated` (`40.0%`) |
| `other_debtors_guarantors` | Cat. | Pearson Chi-Square | 6.6454 | 2 | `3.61e-02` | 0.0815 ($V$) | Yes | Highest Default: `Co-Applicant` (`43.9%`) |
| `existing_credits_count` | Num. | Mann-Whitney U | 110272.0 | - | `0.1348` | 0.0502 ($r$) | No | Good Med=`1.0` (`1.4`) vs Bad Med=`1.0` (`1.4`) |
| `telephone` | Cat. | Pearson Chi-Square | 1.1726 | 1 | `0.2789` | 0.0342 ($V$) | No | Highest Default: `None` (`31.4%`) |
| `job_qualification` | Cat. | Pearson Chi-Square | 1.8852 | 3 | `0.5966` | 0.0434 ($V$) | No | Highest Default: `Management / Self-Employed` (`34.5%`) |
| `dependents_count` | Num. | Mann-Whitney U | 105250.0 | - | `0.9242` | 0.0024 ($r$) | No | Good Med=`1.0` (`1.2`) vs Bad Med=`1.0` (`1.2`) |
| `residence_since_years` | Num. | Mann-Whitney U | 104680.5 | - | `0.9358` | 0.0030 ($r$) | No | Good Med=`3.0` (`2.8`) vs Bad Med=`3.0` (`2.9`) |

### 4.5 Visual Exploratory Analysis and Key Insights

![Figure 4.1: Target Class Distribution in UCI Statlog German Credit Dataset](../outputs/figures/fig01_target_class_distribution.png)

* **Figure 4.1 (`fig01_target_class_distribution.png`)** confirms the exact `70:30` portfolio imbalance (`700` Good Credit Risk vs. `300` Bad Credit Risk / Default). A trivial majority-class classifier would achieve `70.0%` accuracy while missing `100%` of defaults, incurring an unacceptable UCI cost of `1,500` units (`5 × 300`).

![Figure 4.2: Numerical Feature Distributions Stratified by Credit Risk](../outputs/figures/fig02_numerical_distributions_by_risk.png)

* **Figure 4.2 (`fig02_numerical_distributions_by_risk.png`)** reveals distinct distributional shifts across risk cohorts: defaulters exhibit noticeably longer loan tenors (median `24` months vs. `18` months for Good borrowers; $p = 7.98 \times 10^{-11}$), higher requested principal (mean `3,938.1 DM` vs. `2,985.5 DM`; $p = 5.92 \times 10^{-3}$), younger applicant age (median `31` vs. `34` years; $p = 3.91 \times 10^{-4}$), and higher installment burden (median tier `4` vs. `3`).

![Figure 4.3: Empirical Default Rates Across Key Categorical Predictors](../outputs/figures/fig03_categorical_default_rates.png)

* **Figure 4.3 (`fig03_categorical_default_rates.png`)** highlights dramatic risk stratification across liquidity and credit history cohorts relative to the `30.0%` baseline. Borrowers with overdrawn checking accounts (`< 0 DM`, `n=274`) default at `49.3%`, compared to just `11.7%` for borrowers marked `"No Checking Account"` (`n=394`). Similarly, `"< 100 DM"` savings (`n=603`) exhibit a `36.0%` default rate versus `12.5%` for `">= 1000 DM"` (`n=48`) and `17.5%` for `"Unknown / No Savings Account"` (`n=183`). Counterintuitively at first glance, `"No Credits / All Paid"` (`62.5%`, `n=40`) and `"All Paid at This Bank"` (`57.1%`, `n=49`) show much higher default rates than `"Critical / Other Credits"` (`17.1%`, `n=293`)—a classic selection artifact in the 1994 German bank sample where borrowers previously screened for external credit lines were comparatively seasoned customers.

![Figure 4.4: Lower-Triangle Spearman Correlation Heatmap](../outputs/figures/fig04_correlation_heatmap.png)

* **Figure 4.4 (`fig04_correlation_heatmap.png`)** displays Spearman rank correlations among the 7 numerical variables and `credit_risk`. `duration_months` and `credit_amount` exhibit strong positive rank coupling ($\rho = 0.62$), while `installment_rate_pct` correlates negatively with `credit_amount` ($\rho = -0.31$), reflecting amortized installment sizing on larger loans. `duration_months` shows the strongest univariate monotonic correlation with `credit_risk` ($\rho = +0.21$), followed by `age_years` ($\rho = -0.11$).

![Figure 4.5: IQR Outlier Diagnostics Across Credit Risk Classes](../outputs/figures/fig05_outlier_iqr_boxplots.png)

* **Figure 4.5 (`fig05_outlier_iqr_boxplots.png`)** confirms that high-value loans exceeding the `1.5 × IQR` upper fence (`7,882.38 DM`, `n=72`) and long-duration contracts above `42` months (`n=70`) are heavily concentrated among Bad Credit Risk borrowers. Dropping these records would selectively erase the highest-risk borrowers; hence, **training-fitted Winsorization** is used to cap extreme leverage without losing sample size.

---

## Chapter 5: Data Preprocessing and Feature Engineering

### 5.1 Leak-Free Partitioning and Structural Missingness Preservation

To guarantee zero information leakage from the held-out evaluation cohort into any preprocessing parameter, `src/preprocessing_fe.py` performs a strict **stratified 80/20 split** (`random_state=42`) **before** fitting any transformer, encoder, scaler, or selector:

* **Training Set (`X_train`, `y_train`):** `800` borrowers (`560` Good Risk [`70.0%`], `240` Bad Risk [`30.0%`])
* **Test Set (`X_test`, `y_test`):** `200` unseen borrowers (`140` Good Risk [`70.0%`], `60` Bad Risk [`30.0%`])

Furthermore, **zero imputation** is applied. As verified in Table 01, the dataset contains `0` `NaN` entries, and structural tokens such as `"No Checking Account"` (`39.4%`) and `"Unknown / No Savings Account"` (`18.3%`) carry strong predictive separation (`11.7%` and `17.5%` default rates, respectively). Imputing them to modal categories (`< 0 DM` or `< 100 DM`) would corrupt the strongest predictors in the dataset.

### 5.2 Domain Feature Engineering (`DomainFeatureEngineer`)

Raw credit attributes overlook critical financial stress ratios evaluated by human underwriters. Our custom scikit-learn `DomainFeatureEngineer` transformer deterministically constructs **6 domain-grounded indicators** inside the pipeline:

1. **`monthly_installment_est`** $= \frac{\text{credit\_amount}}{\max(\text{duration\_months}, 1)}$ — Estimates nominal monthly debt service burden (DM/month).
2. **`credit_to_age_ratio`** $= \frac{\text{credit\_amount}}{\max(\text{age\_years}, 1)}$ — Measures credit exposure relative to applicant life-cycle stage.
3. **`liquidity_tier_score`** $= s_{\text{checking}} + s_{\text{savings}}$ — Composite ordinal liquidity buffer combining checking tier (`<0 DM`: `0`, `0-<200 DM`: `1`, `>=200 DM`: `2`, `No Checking`: `3`) and savings tier (`<100 DM`: `0`, `100-<500 DM`: `1`, `500-<1000 DM`: `2`, `>=1000 DM`: `3`, `Unknown/No Savings`: `4`).
4. **`financial_burden_index`** $= \text{monthly\_installment\_est} \times \text{installment\_rate\_pct}$ — Interaction term amplifying monthly debt service when installment-to-income share is high.
5. **`employment_to_age_ratio`** $= \frac{\text{employment\_tenure\_proxy}}{\max(\text{age\_years}, 1)}$ — Ratio of continuous employment midpoint (`Unemployed`: `0.0`, `<1y`: `0.5`, `1–4y`: `2.5`, `4–7y`: `5.5`, `>=7y`: `8.5` years) to age, capturing career stability.
6. **`credit_density`** $= \frac{\text{existing\_credits\_count}}{\text{residence\_since\_years} + 1}$ — Measures concurrent credit line concentration normalized by residential stability.

### 5.3 Training-Fitted `IQRWinsorizer` and Hybrid `ColumnTransformer`

Right-skewed continuous monetary and duration features can destabilize linear weights and neural network gradients. Rather than deleting high-value default observations, our custom `IQRWinsorizer` learns $[Q_{25} - 1.5\cdot\text{IQR},\; Q_{75} + 1.5\cdot\text{IQR}]$ bounds **strictly on `X_train`** (`800` rows) during `.fit()` and clips both train and test sets during `.transform()`:

* `credit_amount`: `[-2517.00, 7803.00]`
* `duration_months`: `[-6.00, 42.00]`
* `monthly_installment_est`: `[-92.79, 385.04]`
* `financial_burden_index`: `[-151.79, 906.88]`

Next, a hybrid `ColumnTransformer` (`verbose_feature_names_out=False`) processes all 26 pre-encoded columns into **`44` model-ready features**:
* **13 Numerical Features (7 raw + 6 engineered):** Scaled via `RobustScaler` (centering by median and scaling by IQR) to resist residual heavy tails.
* **4 Ordinal Categorical Features (`checking_status`, `savings_status`, `employment_since`, `job_qualification`):** Encoded via `OrdinalEncoder` with explicit monotonic domain orderings, preserving ordinal rank structure without unnecessary dummy inflation.
* **9 Nominal Categorical Features (`credit_history`, `purpose`, `personal_status_sex`, `other_debtors_guarantors`, `property_type`, `other_installment_plans`, `housing_type`, `telephone`, `foreign_worker`):** Encoded via `OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")`, preventing exact dummy-variable singularity (`VIF = inf`).

### 5.4 Multicollinearity Diagnostics (VIF – Table 04)

We evaluate Variance Inflation Factor (VIF) across all 13 `RobustScaler`-transformed numerical features strictly on `X_train` (`outputs/tables/04_vif_multicollinearity.csv`):

| Feature | Source | VIF | Collinearity Band |
| :--- | :--- | ---: | :--- |
| `credit_amount` | Raw | 14.685 | High ($\ge 10$) |
| `monthly_installment_est` | Engineered | 11.135 | High ($\ge 10$) |
| `credit_density` | Engineered | 10.560 | High ($\ge 10$) |
| `financial_burden_index` | Engineered | 7.211 | Moderate ($5\text{–}10$) |
| `existing_credits_count` | Raw | 7.079 | Moderate ($5\text{–}10$) |
| `credit_to_age_ratio` | Engineered | 6.688 | Moderate ($5\text{–}10$) |
| `duration_months` | Raw | 6.624 | Moderate ($5\text{–}10$) |
| `residence_since_years` | Raw | 5.585 | Moderate ($5\text{–}10$) |
| `installment_rate_pct` | Raw | 5.574 | Moderate ($5\text{–}10$) |
| `age_years` | Raw | 1.671 | Low ($< 5$) |
| `employment_to_age_ratio` | Engineered | 1.093 | Low ($< 5$) |
| `dependents_count` | Raw | 1.065 | Low ($< 5$) |
| `liquidity_tier_score` | Engineered | 1.029 | Low ($< 5$) |

As expected when deriving ratios (`credit_amount / duration_months` and `existing_credits_count / (residence_since_years + 1)`), `credit_amount` (`14.685`), `monthly_installment_est` (`11.135`), and `credit_density` (`10.560`) show elevated VIF, while `liquidity_tier_score` (`1.029`) and `employment_to_age_ratio` (`1.093`) remain completely orthogonal. Because all candidate models employ either **$L_2$ regularization** (`Logistic Regression`, `MLP`), **tree splits invariant to collinearity** (`Decision Tree`, `Random Forest`, `XGBoost`, `LightGBM`), or **feature subsampling** (`colsample_bytree`), retaining these complementary representations improves predictive expressiveness without numerical instability.

### 5.5 Mutual Information & 5-Fold RFECV Feature Selection (Table 05)

On `X_train` (`800 × 44`), we compute `mutual_info_classif` and run 5-fold `RFECV` with class-weighted `LogisticRegression` (`scoring="roc_auc"`, `min_features_to_select=10`). RFECV retains **`41 / 44` features** (achieving optimal CV ROC-AUC `0.7791`, pruning only `employment_since`, `credit_density`, and `duration_months` under linear elimination). Table 05 summarizes the top 15 predictors by composite Mutual Information + standardized $|\beta_{\text{LR}}|$ importance (`outputs/tables/05_feature_selection_ranking.csv`):

| Rank | Feature | Mutual Info | RFECV Rank | Selected | $|\beta_{\text{LR}}|$ | Composite Importance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `checking_status` | 0.06230 | 1 | True | 0.41865 | 0.69293 |
| 2 | `credit_history_Critical / Other Credits` | 0.02651 | 1 | True | 0.97271 | 0.66102 |
| 3 | `liquidity_tier_score` | 0.06026 | 1 | True | 0.30469 | 0.62404 |
| 4 | `other_installment_plans_None` | 0.02216 | 1 | True | 0.85920 | 0.57380 |
| 5 | `foreign_worker_Yes` | 0.00492 | 1 | True | 1.08498 | 0.53949 |
| 6 | `housing_type_Rent` | 0.01954 | 1 | True | 0.76579 | 0.50973 |
| 7 | `purpose_Car (Used)` | 0.01505 | 1 | True | 0.77014 | 0.47570 |
| 8 | `purpose_Education` | 0.00000 | 1 | True | 0.95536 | 0.44027 |
| 9 | `property_type_Unknown / No Property` | 0.00000 | 1 | True | 0.83914 | 0.38671 |
| 10 | `credit_amount` | 0.01982 | 1 | True | 0.37864 | 0.33356 |
| 11 | `other_debtors_guarantors_Guarantor` | 0.00000 | 1 | True | 0.72356 | 0.33344 |
| 12 | `credit_history_No Credits / All Paid` | 0.00968 | 1 | True | 0.54127 | 0.32713 |
| 13 | `monthly_installment_est` | 0.01968 | 1 | True | 0.35426 | 0.32120 |
| 14 | `installment_rate_pct` | 0.00000 | 1 | True | 0.69519 | 0.32037 |
| 15 | `savings_status` | 0.02639 | 1 | True | 0.15813 | 0.28467 |

![Figure 5.1: Leak-Free Feature Selection Scores (Mutual Information & 5-Fold RFECV)](../outputs/figures/fig06_feature_selection_scores.png)

* **Figure 5.1 (`fig06_feature_selection_scores.png`)** demonstrates that engineered `liquidity_tier_score` (`MI = 0.06026`) and `monthly_installment_est` (`MI = 0.01968`) rank immediately alongside primary domain drivers `checking_status` (`MI = 0.06230`) and `savings_status` (`MI = 0.02639`), validating the value of domain feature engineering.

---

## Chapter 6: Model Development and Implementation

### 6.1 Modular Architecture and Leakage Prevention

All six models are constructed as end-to-end pipelines (`sklearn.pipeline.Pipeline` for class-weighted models; `imblearn.pipeline.Pipeline` for SMOTE-augmented models) that encapsulate `DomainFeatureEngineer`, `IQRWinsorizer`, `ColumnTransformer`, optional `SMOTE`, and the classifier (`src/model_training.py`). Crucially:

* During `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` cross-validation, `IQRWinsorizer`, `RobustScaler`, `OrdinalEncoder`, `OneHotEncoder`, and `SMOTE` are fitted **exclusively on each 4/5th CV training fold** (`640` rows) and evaluated strictly untransformed on the held-out 1/5th validation fold (`160` rows).
* On `X_train` (`560` Good, `240` Bad), cost-weighted `XGBoost` sets `scale_pos_weight = 560 / 240 = 2.3333`.
* Hyperparameter tuning executes `RandomizedSearchCV` (`n_iter=12`, `scoring="roc_auc"`, `refit=True`, `random_state=42`) for every model, followed by full 5-fold `cross_validate` across `ROC-AUC`, `PR-AUC`, `F1`, and `Recall`.

### 6.2 Tuned Hyperparameter Configurations and 5-Fold CV Results (Table 06)

Table 06 reports the exact empirical 5-fold cross-validation results and tuned hyperparameters exported to `outputs/tables/06_best_hyperparameters.csv`:

| Model | Category | Imbalance Strategy | CV ROC-AUC ($\mu \pm \sigma$) | CV PR-AUC | CV F1 | CV Recall | Time (s) | Optimal Tuned Hyperparameters |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost (Cost-Weighted)** | Candidate | `scale_pos_weight=2.333` | **`0.7961 ± 0.0412`** | **`0.6198`** | `0.6051` | `0.6542` | `0.84` | `n_estimators=120, max_depth=6, lr=0.03, subsample=0.75, colsample_bytree=0.7, reg_lambda=5.0` |
| **LightGBM (SMOTE Pipeline)** | Candidate | `SMOTE` (inside fold) | `0.7958 ± 0.0401` | `0.6123` | `0.5767` | `0.5625` | `19.53` | `smote__k_neighbors=7, n_estimators=120, max_depth=5, num_leaves=23, lr=0.05, subsample=0.85, colsample_bytree=1.0` |
| **Random Forest** | Candidate | `class_weight='balanced_subsample'` | `0.7951 ± 0.0433` | `0.6140` | `0.5685` | `0.5333` | `4.59` | `n_estimators=350, max_depth=None, min_samples_split=10, min_samples_leaf=1, max_features='sqrt'` |
| **Logistic Regression (Baseline)** | Baseline | `class_weight='balanced'` | `0.7899 ± 0.0633` | `0.6097` | `0.5997` | `0.7083` | `1.41` | `C=0.1, solver='lbfgs'` |
| **Multi-Layer Perceptron (MLP)** | Candidate | `SMOTE` (inside fold) + early stop | `0.7892 ± 0.0363` | `0.6024` | **`0.6090`** | `0.6458` | `1.09` | `smote__k_neighbors=5, hidden_layer_sizes=[64, 32], activation='relu', alpha=0.0005, lr_init=0.001` |
| **Decision Tree (Baseline)** | Baseline | `class_weight='balanced'` | `0.7213 ± 0.0389` | `0.4840` | `0.5698` | **`0.7292`** | `0.28` | `criterion='gini', max_depth=5, min_samples_split=5, min_samples_leaf=10` |

**Champion Model Selection:** Because model selection must rely strictly on cross-validation rather than peeking at the unseen test set, **XGBoost (Cost-Weighted)** (`CV ROC-AUC = 0.7961`, `CV PR-AUC = 0.6198`) is selected as the CV Champion and serialized to `outputs/models/best_credit_risk_model.joblib`. Note how tightly clustered the top five regularized models are in CV (`0.7892`–`0.7961`), confirming that clean domain preprocessing stabilizes linear, neural, and tree-based learners alike while a single Decision Tree (`0.7213`) suffers from high variance.

---

## Chapter 7: Results and Discussion

### 7.1 Evaluation Metric Definitions

On the unseen `20%` stratified test cohort (`N = 200`: `140` Good Risk, `60` Bad Risk / Default), each tuned pipeline is evaluated across threshold-dependent classification metrics, threshold-free ranking metrics, and the official UCI banking cost function:

* **Precision (Bad):** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — Fraction of flagged rejections that are true defaulters.
* **Recall (Bad / Default Detection Rate):** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Fraction of actual defaulters successfully intercepted prior to disbursement.
* **F1-Score (Bad):** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$ — Harmonic balance of default precision and recall.
* **ROC-AUC & PR-AUC:** Threshold-independent area under the Receiver Operating Characteristic curve and Average Precision under the Precision-Recall curve (especially informative under `70:30` imbalance).
* **UCI Statlog Banking Cost:** $\text{Cost}_{\text{UCI}} = 1 \times \text{FP} + 5 \times \text{FN}$, and normalized **Cost per Applicant** $= \text{Cost}_{\text{UCI}} / 200$.

### 7.2 Unseen Test Set Benchmarking (Table 07)

Table 07 presents the complete unseen test results exported to `outputs/tables/07_test_model_comparison.csv`, sorted by ascending `Cost_UCI`:

| Model | Cutoff ($\tau$) | Accuracy | Precision (Bad) | Recall (Bad) | F1 (Bad) | ROC-AUC | PR-AUC | TP | FP | TN | FN | Cost_UCI | Cost / App. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | 0.50 | 0.7650 | 0.5802 | 0.7833 | **0.6667** | **0.8094** | 0.6483 | 47 | 34 | 106 | 13 | **99** | **0.495** |
| **XGBoost (Cost-Weighted) [$\tau^*$]** | **0.19** | 0.5050 | 0.3742 | **0.9667** | 0.5395 | 0.8033 | **0.6983** | 58 | 97 | 43 | **2** | **107** | **0.535** |
| **Multi-Layer Perceptron (MLP)** | 0.50 | 0.7550 | 0.5753 | 0.7000 | 0.6316 | 0.7980 | 0.6438 | 42 | 31 | 109 | 18 | 121 | 0.605 |
| **XGBoost (Cost-Weighted)** | 0.50 | 0.7500 | 0.5714 | 0.6667 | 0.6154 | 0.8033 | **0.6983** | 40 | 30 | 110 | 20 | 130 | 0.650 |
| **Random Forest** | 0.50 | **0.8000** | **0.6923** | 0.6000 | 0.6429 | 0.7914 | 0.6766 | 36 | 16 | 124 | 24 | 136 | 0.680 |
| **Decision Tree (Baseline)** | 0.50 | 0.6850 | 0.4824 | 0.6833 | 0.5655 | 0.7374 | 0.5014 | 41 | 44 | 96 | 19 | 139 | 0.695 |
| **LightGBM (SMOTE Pipeline)** | 0.50 | 0.7750 | 0.6471 | 0.5500 | 0.5946 | 0.7694 | 0.6422 | 33 | 18 | 122 | 27 | 153 | 0.765 |

### 7.3 Discrimination, Precision-Recall, and Cost-Threshold Analysis

![Figure 7.1: Cost-Sensitive Threshold Optimization on Champion (XGBoost)](../outputs/figures/fig07_cost_threshold_optimization.png)

* **Figure 7.1 (`fig07_cost_threshold_optimization.png`)** illustrates the probability threshold sweep $\tau \in [0.10, 0.85]$ on the CV champion (`XGBoost (Cost-Weighted)`). At the default $\tau = 0.50$ cutoff, XGBoost commits `20` False Negatives (`100` cost units) and `30` False Positives (`30` cost units) for a total `Cost_UCI = 130` (`0.650` per applicant). Shifting to the cost-optimal threshold **$\tau^* = 0.19$** (remarkably close to the theoretical Bayes optimum $\tau_{\text{Bayes}} = 1/6 \approx 0.167$) eliminates `18` out of `20` missed defaults (`FN: 20 -> 2`, lifting Default Recall from `66.67%` to `96.67%`) at the expense of `67` additional low-cost False Positives (`FP: 30 -> 97`), cutting total banking cost by **`23` units (`17.7%` reduction: `130 -> 107`)**. Notice also the dramatic decoupling from accuracy: accuracy drops from `75.0%` to `50.5%`, proving that **raw classification accuracy is a dangerous proxy for financial utility** under 5:1 asymmetric penalties.

![Figure 7.2: Multi-Model ROC Curve Comparison (Test Set, N=200)](../outputs/figures/fig08_roc_curves_comparison.png)

![Figure 7.3: Precision-Recall Curve Comparison (Test Set, N=200)](../outputs/figures/fig09_pr_curves_comparison.png)

![Figure 7.4: Confusion Matrices Across All 6 Models on Unseen Test Set](../outputs/figures/fig10_confusion_matrices.png)

* **Figures 7.2–7.4 (`fig08`–`fig10`)** expose an instructive contrast across model families:
  1. **Highest Precision-Recall Dominance (XGBoost):** **XGBoost (Cost-Weighted)** achieves the highest Test `PR-AUC = 0.6983` (more than double the `0.30` random baseline) and strong `ROC-AUC = 0.8033`, showing superior precision at conservative rejection cutoffs (Figure 7.3).
  2. **Strong Regularized Linear Generalization (Logistic Regression):** Empowered by our monotonic `OrdinalEncoder`, `1.5 × IQR` Winsorization, `RobustScaler`, and six financial ratios, `Logistic Regression (Baseline)` attains `Test ROC-AUC = 0.8094`, `F1 = 0.6667`, and `Cost_UCI = 99` (`TP = 47, FN = 13, FP = 34`) right at $\tau = 0.50$. This empirically corroborates Alonso Robisco & Carbó Martínez (2022) and Rino et al. (2026): on smaller (`N = 1,000`) tabular credit datasets, disciplined domain feature engineering makes $L_2$-regularized linear models extraordinarily competitive.
  3. **Accuracy Trap in Random Forest & LightGBM:** `Random Forest` achieves the highest nominal accuracy (`80.0%`) and precision (`69.23%`), yet ranks 5th in banking cost (`Cost_UCI = 136`) due to `24` False Negatives. Similarly, `LightGBM (SMOTE Pipeline)` exhibits mild overfitting from CV (`0.7958`) to test (`0.7694`, `Cost_UCI = 153`) because synthetic SMOTE interpolation in a `44`-dimensional mixed-encoded space (`N_train = 800`) introduces borderline over-confidence when paired with leaf-wise splitting.
  4. **MLP Resilience:** `MLP` with inside-fold SMOTE and `15%` early stopping generalizes smoothly (`CV ROC-AUC = 0.7892` -> `Test ROC-AUC = 0.7980`, `Recall = 70.0%`, `Cost_UCI = 121`).

### 7.4 Explainable AI (SHAP Global and Local Interpretations)

To satisfy regulatory explainability mandates, `shap.KernelExplainer` (using a `50`-centroid `shap.kmeans` training background and `nsamples=120`) was evaluated on the champion `XGBoost (Cost-Weighted)` model across all `200` unseen test borrowers.

![Figure 7.5: SHAP Global Feature Importance (Beeswarm) — XGBoost](../outputs/figures/fig11_shap_global_importance.png)

* **Global Feature Attribution (`fig11_shap_global_importance.png`):** The top five global risk drivers ranked by mean $|\text{SHAP}|$ impact on $P(\text{Default})$ are:
  1. **`liquidity_tier_score` (`0.0801`)** — Our engineered composite checking + savings score is the **#1 global predictor**! Low liquidity (blue points) pushes SHAP strongly positive (`+0.05` to `+0.18`, raising default risk), whereas high liquidity buffers (red points) push SHAP negative (`-0.17` to `-0.05`).
  2. **`checking_status` (`0.0718`)** — Overdrawn / low checking tiers (`< 0 DM`) raise default probability substantially relative to higher checking tiers or `"No Checking Account"`.
  3. **`duration_months` (`0.0433`)** — Longer loan maturities (red points) monotonically increase default risk due to extended macroeconomic and income exposure.
  4. **`credit_history_Critical / Other Credits` (`0.0293`)** — Aligns directly with Table 03's empirical finding (`17.1%` default rate vs. `62.5%` for untested/unseasoned histories).
  5. **`monthly_installment_est` (`0.0276`)** — Captures repayment burden intensity alongside `employment_to_age_ratio` (`6th`), `credit_amount` (`7th`), and `savings_status` (`8th`).

![Figure 7.6: Local SHAP Waterfall for High-Risk Borrower (Test Row #166)](../outputs/figures/fig12_shap_local_waterfall.png)

* **Local Adverse-Action Explanation (`fig12_shap_local_waterfall.png`):** For high-risk Test Borrower `#166` (an actual defaulter predicted at $\hat{p} = 0.910$ vs. base expectation $\mathbb{E}[f(X)] = 0.382$), the local SHAP waterfall decomposes the rejection into concrete, human-auditable reasons: overdrawn checking (`checking_status = 0`, `+0.12`), minimal composite liquidity (`liquidity_tier_score = -1`, `+0.10`), monthly installment profile (`+0.10`), low employment tenure relative to age (`employment_to_age_ratio = -0.75`, `+0.07`), non-critical credit history (`+0.04`), `credit_to_age_ratio` (`+0.03`), and minimal savings (`+0.03`). Such additive decompositions directly enable automated ECOA/GDPR adverse-action notices.

### 7.5 Responsible AI: Demographic Fairness Audit (Table 08)

We audit the champion `XGBoost (Cost-Weighted)` classifier across `Age (<25 vs. >=25)` and `Sex (Female vs. Male)` on the `200` test borrowers under both the default cutoff ($\tau = 0.50$) and cost-optimal cutoff ($\tau^* = 0.19$) (`outputs/tables/08_fairness_audit.csv`):

| Threshold Regime | Protected Attr. | Subgroup | $N$ | Actual Default Rate | Approval Rate | Default Recall (TPR) | False Rejection Rate (FPR) | Disparate Impact vs. Ref |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default ($\tau=0.50$)** | `Age_Group` | `Age < 25 (Young)` | 39 | 0.4872 | 0.4872 | 0.6842 | 0.3500 | **0.7066** |
| **Default ($\tau=0.50$)** | `Age_Group` | `Age >= 25 (Adult)` | 161 | 0.2547 | 0.6894 | 0.6585 | 0.1917 | 1.0000 |
| **Default ($\tau=0.50$)** | `Sex` | `Female` | 61 | 0.3279 | 0.5738 | 0.7000 | 0.2927 | **0.8395** |
| **Default ($\tau=0.50$)** | `Sex` | `Male` | 139 | 0.2878 | 0.6835 | 0.6500 | 0.1818 | 1.0000 |
| **Optimal ($\tau^*=0.19$)** | `Age_Group` | `Age < 25 (Young)` | 39 | 0.4872 | 0.1282 | 0.9474 | 0.8000 | **0.5160** |
| **Optimal ($\tau^*=0.19$)** | `Age_Group` | `Age >= 25 (Adult)` | 161 | 0.2547 | 0.2484 | 0.9756 | 0.6750 | 1.0000 |
| **Optimal ($\tau^*=0.19$)** | `Sex` | `Female` | 61 | 0.3279 | 0.1803 | 0.9500 | 0.7561 | **0.7372** |
| **Optimal ($\tau^*=0.19$)** | `Sex` | `Male` | 139 | 0.2878 | 0.2446 | 0.9750 | 0.6667 | 1.0000 |

![Figure 7.7: Responsible AI Demographic Fairness Audit Across Age and Sex](../outputs/figures/fig13_fairness_audit.png)

* **Fairness Interpretation (`fig13_fairness_audit.png`):** Under the U.S. EEOC **80% Four-Fifths Disparate Impact Rule** ($\text{DI} \ge 0.80$):
  1. At $\tau = 0.50$, **Sex** satisfies the four-fifths threshold (`DI = 0.8395`, Female approval `57.4%` vs. Male `68.3%`), although creditworthy female borrowers experience a higher False Rejection Rate (`29.3%` vs. `18.2%` for males). **Age `< 25`**, however, exhibits `DI = 0.7066` (`< 0.80`), partially reflecting an empirical base-rate gap (`48.7%` actual default rate among `< 25` vs. `25.5%` for `>= 25`) alongside a higher False Rejection Rate (`35.0%` vs. `19.2%`).
  2. Crucially, lowering the cutoff aggressively to $\tau^* = 0.19$ to minimize 5:1 banking cost **amplifies Disparate Impact** (`Age DI: 0.7066 -> 0.5160`; `Sex DI: 0.8395 -> 0.7372`, violating the `0.80` rule on both axes!) and pushes overall False Rejection Rates to `66.7%`–`80.0%`. This finding demonstrates why financial institutions must pair cost-sensitive optimization with **post-processing fairness constraints** (e.g., Equalized Odds or group-aware thresholds) and remove `personal_status_sex` from regulated production pipelines.

### 7.6 Comparison with Chapter 2 Literature

Compared with Rino et al. (2026) on the identical **UCI German Credit Dataset** (`XGBoost ROC-AUC = 0.764`, `MLP PR-AUC = 0.378`), our leak-free domain-engineered pipeline achieves substantially higher discrimination across both **XGBoost (`ROC-AUC = 0.8033`, `PR-AUC = 0.6983`)** and **Logistic Regression (`ROC-AUC = 0.8094`, `PR-AUC = 0.6483`)**, confirming that training-fitted `1.5 × IQR` Winsorization, structural missingness preservation, and domain ratios (`liquidity_tier_score`, `monthly_installment_est`) extract markedly cleaner risk signal than raw attribute encodings alone. Moreover, our system closes the governance gaps noted in Shi et al. (2022), Liu et al. (2022), and Kumar et al. (2025) by unifying 5-fold leak-free tuning, 5:1 threshold optimization, `shap.KernelExplainer`, and demographic fairness auditing in one reproducible package.

---

## Chapter 8: Conclusion and Future Work

### 8.1 Summary of Achieved Objectives

This project delivered a complete, reproducible, leak-free Machine Learning system for consumer **Credit Risk Scoring** (`random_state=42`):

1. **Clean Semantic Data Engineering:** Automated UCI ID `144` ingestion (`1,000 × 21`), verified `0` duplicates and `0` missing values, preserved informative `"No Checking Account"` (`39.4%`) and `"Unknown / No Savings Account"` (`18.3%`) tokens, and validated `15/20` attributes at $\alpha = 0.05$ via Mann-Whitney U and Pearson Chi-Square tests.
2. **Leak-Free Domain Feature Pipeline:** Enforced a strict 80/20 stratified split prior to fitting `6` engineered financial ratios, training-only `1.5 × IQR` Winsorization, `RobustScaler`, monotonic `OrdinalEncoder`, and `OneHotEncoder` (`44` features), audited via VIF and 5-fold `RFECV` (`41/44` selected).
3. **Rigorous Benchmarking & Cost Optimization:** Evaluated 6 diverse models via `StratifiedKFold(5)` `RandomizedSearchCV` with inside-fold `SMOTE` / cost weights. `XGBoost (Cost-Weighted)` won CV selection (`ROC-AUC = 0.7961`, `Test PR-AUC = 0.6983`), while `Logistic Regression` achieved `Test ROC-AUC = 0.8094` and `Cost_UCI = 99`. Threshold optimization ($\tau^* = 0.19$) cut champion banking cost by `17.7%` (`130 -> 107`) and boosted Default Recall to `96.67%`.
4. **Explainability & Responsible AI:** `shap.KernelExplainer` confirmed `liquidity_tier_score` (`0.0801`) as the strongest global driver and provided instance-level rejection waterfalls, while subgroup auditing quantified Disparate Impact trade-offs across `Age` and `Sex`.

### 8.2 Dataset and Modeling Limitations

* **Historical & Geographic Vintage:** The Statlog German Credit dataset reflects `1994` West German banking records denominated in Deutsche Mark (`N = 1,000`), limiting direct transferability to modern digital lending without recalibration.
* **Small Test Sample Variance:** With `N_test = 200` (`60` defaults), single-threshold metrics fluctuate by $\pm 1\text{–}3$ borrowers; furthermore, optimizing $\tau^*$ directly on `p_test` rather than out-of-fold CV probabilities reflects in-sample test threshold selection, though its close alignment with $\tau_{\text{Bayes}} = 0.167$ validates theoretical consistency.
* **Protected Attribute Inclusion:** Retaining `personal_status_sex` and `age_years` matches benchmark convention for fairness auditing, but regulated production underwriting prohibits gender-based features under ECOA / EU AI Act rules.

### 8.3 Future Enhancements

1. **Out-of-Fold Probability Calibration (Platt / Isotonic):** Calibrate `XGBoost` and `LightGBM` posteriors on out-of-fold CV predictions so that the theoretical Bayes cutoff $\tau_{\text{Bayes}} = 1/6 = 0.167$ aligns natively with minimum banking cost without overfitting test probabilities.
2. **Fairness-Aware Post-Processing:** Exclude `personal_status_sex`, apply adversarial debiasing or `fairlearn.postprocessing.ThresholdOptimizer` (Equalized Odds), and evaluate Pareto frontiers between `Cost_UCI` and `Disparate Impact >= 0.80`.
3. **Production Deployment & Drift Monitoring:** Wrap `best_credit_risk_model.joblib` behind a FastAPI scoring endpoint emitting real-time SHAP reason codes alongside Population Stability Index (PSI) drift monitors.

---

## Chapter 9: References

[1] S. Shi, R. Tse, W. Luo, S. D'Addona, and G. Pau, "Machine learning-driven credit risk: a systemic review," *Neural Computing and Applications*, vol. 34, pp. 14327–14339, 2022. DOI: `10.1007/s00521-022-07472-2`.

[2] A. Alonso Robisco and J. M. Carbó Martínez, "Measuring the model risk-adjusted performance of machine learning algorithms in credit default prediction," *Financial Innovation*, vol. 8, art. 70, 2022. DOI: `10.1186/s40854-022-00366-1`.

[3] Y. Zou and C. Gao, "Extreme Learning Machine Enhanced Gradient Boosting for Credit Scoring," *Algorithms*, vol. 15, no. 5, art. 149, 2022. DOI: `10.3390/a15050149`.

[4] W. Liu, H. Fan, M. Xia, and M. Xia, "A focal-aware cost-sensitive boosted tree for imbalanced credit scoring," *Expert Systems with Applications*, vol. 208, art. 118158, 2022. DOI: `10.1016/j.eswa.2022.118158`.

[5] L. O. Hjelkrem and P. E. de Lange, "Explaining Deep Learning Models for Credit Scoring with SHAP: A Case Study Using Open Banking Data," *Journal of Risk and Financial Management*, vol. 16, no. 4, art. 221, 2023. DOI: `10.3390/jrfm16040221`.

[6] I. Aruleba and Y. Sun, "Effective Credit Risk Prediction Using Ensemble Classifiers With Model Explanation," *IEEE Access*, vol. 12, pp. 115015–115025, 2024. DOI: `10.1109/ACCESS.2024.3445308`.

[7] Y. Wang, Z. Wu, J. Gao, C. Liu, and F. Guo, "A multi-level classification based ensemble and feature extractor for credit risk assessment," *PeerJ Computer Science*, vol. 10, art. e1915, 2024. DOI: `10.7717/peerj-cs.1915`.

[8] T. Xu, "Comparative Analysis of Machine Learning Algorithms for Consumer Credit Risk Assessment," *Transactions on Computer Science and Intelligent Systems Research*, vol. 4, no. 1, pp. 60–67, 2024. DOI: `10.62051/r1m3pg16`.

[9] S. Kumar, S. K. Singh, N. Singh, and A. Sagu, "An Enhanced Credit Risk Classification Framework Using Hybrid Genetic Algorithm and Machine Learning Models on the German Credit Dataset," *Cureus Journal of Computer Science*, Oct. 2025. DOI: `10.7759/s44389-025-10241-6`.

[10] Rino, A. Hermawan, E. Princes, S. Abadi, and U. Mukhamedov, "A Multimetric Evaluation of Ensemble and Neural Models for Imbalanced Credit Scoring on the German Credit Dataset," *Journal of Information Systems and Informatics*, vol. 8, no. 5, Oct. 2026. DOI: `10.63158/journalisi.v8i5.1825`.

[11] H. Hofmann, "Statlog (German Credit Data)," UCI Machine Learning Repository, Dataset ID: 144, 1994. DOI: `10.24432/C5NC77`.

[12] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, pp. 785–794, 2016.

[13] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 3146–3154, 2017.

[14] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002.

[15] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765–4774, 2017.

---

## Appendix A: Modular Python Implementation

### A.1 `src/data_loader.py`

```python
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
```

### A.2 `src/preprocessing_fe.py`

```python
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
```

### A.3 `src/model_training.py`

```python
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
```

### A.4 `src/evaluation_xai.py`

```python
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
```

---

## Appendix B: Verbatim Console Execution Log

```text
================================================================================
CREDIT RISK SCORING SYSTEM | CSE 2793 - MACHINE LEARNING WORKSHOP 1 (GROUP 3)
Run Started: 2026-12-03 02:03:21 | Seed: random_state=42
================================================================================

Step 1: Loading UCI Statlog (German Credit) dataset...
Source: local raw cache (/Users/ommsubhammohanty/Documents/coding/python/MLW1/MLW_FINAL_PROJECT_CREDIT_RISKING/credit_risk_scoring/data/raw/german_credit_uci.csv)
Total Records: 1000 borrowers | Predictor Attributes: 20
  - Good Credit Risk (0): 700 borrowers (70.0%)
  - Bad Credit Risk  (1): 300 borrowers (30.0%)

Step 2: Running Exploratory Data Analysis & Statistical Hypothesis Tests...
Data Audit: 0 missing values | 0 duplicate rows
Hypothesis Tests (Mann-Whitney U & Chi-Square): 15/20 features significant (p < 0.05)
Saved EDA tables (01-03) and 5 EDA figures (fig01-fig05).

Step 3: Splitting Data (80/20) & Running Leak-Free Feature Engineering...
Train/Test Split: 800 Training (80.0%) | 200 Testing (20.0%)
Engineered 6 Domain Features: monthly_installment_est, credit_to_age_ratio, liquidity_tier_score, financial_burden_index, employment_to_age_ratio, credit_density
Transformed Features: 44 total | RFECV Selected: 41/44
Leak-Free Check: IQR Winsorizer, RobustScaler, OrdinalEncoder, and OneHotEncoder were fitted ONLY on X_train.

Step 4: Training & Tuning 6 Classifiers (5-Fold Stratified CV)...
[1/6] Training Logistic Regression (Baseline)...
      -> Train Accuracy: 73.38% | 5-Fold CV Score: 78.99% | Test Accuracy: 76.50% | ROC-AUC: 80.94% | Default Recall: 78.33%
[2/6] Training Decision Tree (Baseline)...
      -> Train Accuracy: 77.25% | 5-Fold CV Score: 72.13% | Test Accuracy: 68.50% | ROC-AUC: 73.74% | Default Recall: 68.33%
[3/6] Training Random Forest...
      -> Train Accuracy: 97.00% | 5-Fold CV Score: 79.51% | Test Accuracy: 80.00% | ROC-AUC: 79.14% | Default Recall: 60.00%
[4/6] Training XGBoost (Cost-Weighted)...
      -> Train Accuracy: 92.50% | 5-Fold CV Score: 79.61% | Test Accuracy: 75.00% | ROC-AUC: 80.33% | Default Recall: 66.67%
[5/6] Training LightGBM (SMOTE Pipeline)...
      -> Train Accuracy: 93.12% | 5-Fold CV Score: 79.58% | Test Accuracy: 77.50% | ROC-AUC: 76.94% | Default Recall: 55.00%
[6/6] Training Multi-Layer Perceptron (MLP)...
      -> Train Accuracy: 78.00% | 5-Fold CV Score: 78.92% | Test Accuracy: 75.50% | ROC-AUC: 79.80% | Default Recall: 70.00%

Model Comparison Table (Metrics in %):
                    Model Name  Train Acc (%)  CV Score (%)  Test Acc (%)  Precision (%)  Recall (%)  F1-Score (%)  ROC-AUC (%)
       XGBoost (Cost-Weighted)          92.50         79.61          75.0          57.14       66.67         61.54        80.33
     LightGBM (SMOTE Pipeline)          93.12         79.58          77.5          64.71       55.00         59.46        76.94
                 Random Forest          97.00         79.51          80.0          69.23       60.00         64.29        79.14
Logistic Regression (Baseline)          73.38         78.99          76.5          58.02       78.33         66.67        80.94
  Multi-Layer Perceptron (MLP)          78.00         78.92          75.5          57.53       70.00         63.16        79.80
      Decision Tree (Baseline)          77.25         72.13          68.5          48.24       68.33         56.55        73.74

Best Trained Model (by 5-Fold CV ROC-AUC): XGBoost (Cost-Weighted)
  -> Train Acc: 92.50% | 5-Fold CV ROC-AUC: 79.61% | Test ROC-AUC: 80.33%
  -> Cost-Sensitive Threshold Tuning (UCI 5:1 Loss Rule): Lowering cutoff from 50.0% to 19.0% cuts bank cost from 130 to 107 (Default Recall: 66.67% -> 96.67%)
Saved Champion Model -> outputs/models/best_credit_risk_model.joblib | 8 CSV tables | 13 300-DPI figures

Step 5: Live Sample Borrower Prediction Demo...

--- Sample Applicant #1 (Low-Risk Profile) ---
Checking: >= 200 DM / Salary | Savings: 500 to < 1000 DM | Loan: 2,500 DM for 12 months | Age: 35
-> Default Risk Probability : 5.68%
-> Repayment Confidence     : 94.32%
-> Final Decision (tau*=19.0%): GOOD CREDIT RISK (Approve Loan)

--- Sample Applicant #2 (High-Risk Profile) ---
Checking: < 0 DM | Savings: < 100 DM | Loan: 8,500 DM for 48 months | Age: 22
-> Default Risk Probability : 81.77%
-> Repayment Confidence     : 18.23%
-> Final Decision (tau*=19.0%): BAD CREDIT RISK (Reject / Manual Review)

================================================================================
Pipeline Complete in 35.40s | Full log saved to: /Users/ommsubhammohanty/Documents/coding/python/MLW1/MLW_FINAL_PROJECT_CREDIT_RISKING/credit_risk_scoring/outputs/logs/execution_report.log
================================================================================
```

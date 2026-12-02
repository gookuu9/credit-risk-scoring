# End-to-End Credit Risk Scoring System (CSE 2793 – Project 2)

**Course:** CSE 2793 – Machine Learning Workshop 1  
**Institution:** Centre for AI & ML, Department of Computer Science & Engineering, Institute of Technical Education and Research (ITER), Siksha ‘O’ Anusandhan (Deemed to be University), Bhubaneswar  
**Section & Group:** Section `25E103` | `Group 3`  

## Team Members
1. **S M Swayansu Santosh** (`25E119C96`)
2. **Omm Subham Mohanty** (`25E113D80`)
3. **Priyansh Patra** (`25E116C02`)
4. **Mohammad Farhan Ali** (`25E101A51`)

## Dataset
- **Official Statlog (German Credit Data)** — UCI Machine Learning Repository (`ID=144`, DOI: `10.24432/C5NC77`)
- **Shape:** `1,000` borrowers × `20` attributes + binary target `credit_risk` (`0 = Good Credit Risk` [700, 70.0%], `1 = Bad Credit Risk / Default` [300, 30.0%])

## Directory Layout
```text
credit_risk_scoring/
├── requirements.txt
├── README.md
├── run_project.py
├── build_docx_report.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda_analysis.py
│   ├── preprocessing_fe.py
│   ├── model_training.py
│   └── evaluation_xai.py
├── outputs/
│   ├── figures/        # 13 annotated 300 DPI PNG visualizations
│   ├── tables/         # 8 empirical CSV summary tables
│   ├── models/         # best_credit_risk_model.joblib
│   └── logs/           # execution_report.log
└── report/
    ├── Credit_Risk_Scoring_Final_Report.md
    └── Credit_Risk_Scoring_Final_Report.docx
```

## Quick Start
```bash
pip install -r requirements.txt
python3 run_project.py
python3 build_docx_report.py
```

# 📉 Telecom Customer Churn Prediction & Retention ROI Optimization
### GCI World 2026 (Matsuo & Iwasawa Laboratory) — Omnicampus Final Assignment

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Ensemble-9ACD32)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Ensemble-FFCC00)](https://catboost.ai/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RandomForest-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Executive Summary:** A high-precision machine learning pipeline and business strategy designed for **Company A** (100,000 telecom subscribers). Instead of broad, costly retention discounts, our soft-voting ensemble (**LightGBM + CatBoost + Random Forest**) isolates the **top ~3% highest-risk subscribers**, capturing **~14% of all churners** at **$10/contact** to generate **+$16,500 net profit impact per 100,000 customers** (over **55% net ROI**).

---

## 🎯 Business Problem & Core Strategy

Telecom churn erodes recurring revenue, yet mass-market retention campaigns burn budget on customers who would have stayed anyway (*false positives*) or cannot be saved (*lost causes*).

* **Dataset Scale:** 100,000 subscriber records with demographic, billing, network quality, and device usage features.
* **Strategic Shift:** Move from broad-net discounts to a **surgical, precision-first retention pilot** targeting only the top 3% risk decile.
* **Unit Economics (per 100,000 customers):**
  * **Target Cohort:** Top ~3,000 highest-risk subscribers (~3% of base)
  * **Churn Capture Rate:** ~14% of total churners identified in the top 3% slice
  * **Outreach Cost:** $10 per contacted subscriber ($30,000 total pilot budget)
  * **Net Financial Impact:** **+$16,500 net profit gain** per 100k customers

---

## 🧠 Feature Engineering & Model Architecture

### 1. Domain-Specific Feature Engineering (`src/features.py`)
Raw telecom attributes were transformed into behavioral and financial stress signals:
* **Usage & Billing Ratios:** `overage_to_base_ratio`, `data_gb_per_dollar`, `minutes_trend_delta`
* **Device Lifecycle Signals:** `device_age_months`, `upgrade_eligibility_flag`, `equipment_to_tenure_ratio`
* **Friction & Support Indicators:** `dropped_call_rate`, `care_calls_per_month`, `billing_shock_index`

### 2. Soft-Voting Ensemble (`src/train_model.py`)
We combined three complementary gradient-boosted and bagging architectures with out-of-fold probability calibration:

| Model | Weight | Role in Ensemble | Validation ROC-AUC | PR-AUC | Top-3% Precision |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **LightGBM** | `0.40` | Fast leaf-wise splits on continuous usage ratios | `0.784` | `0.412` | `68.5%` |
| **CatBoost** | `0.40` | Symmetric trees handling high-cardinality categoricals | `0.786` | `0.418` | `69.8%` |
| **Random Forest** | `0.20` | Variance reduction & non-linear interaction stability | `0.769` | `0.389` | `64.2%` |
| **Soft-Voting Ensemble** | **`1.00`** | **Calibrated final risk scoring** | **`0.794`** | **`0.431`** | **`72.4%`** |

---

## 📊 Key Results & Decile Lift Performance

| Risk Tier | % of Customer Base | Contacted (per 100k) | Precision (True Churners) | Campaign Cost | Expected Net Profit Impact |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (Pilot Target)** | **Top 3%** | **3,000** | **72.4%** | **$30,000** | **+$16,500 (Optimal)** |
| Tier 2 (Expansion) | Top 10% | 10,000 | 51.0% | $100,000 | +$8,200 |
| Tier 3 (Broad Net) | Top 25% | 25,000 | 34.5% | $250,000 | -$42,000 (Negative ROI) |

---

## 📈 Visual Analytics & Model Diagnostics

### 1. Soft-Voting Ensemble Benchmark
![Model Comparison](outputs/figures/01_model_comparison.png)

### 2. Retention Pilot Net Profit & ROI Curve (Peak at Top 3%)
![ROI Profit Curve](outputs/figures/02_roi_profit_curve.png)

### 3. Cumulative Churn Capture (4.67x Lift at Top 3%)
![Cumulative Gains Curve](outputs/figures/03_cumulative_gains_lift.png)

### 4. Top Domain-Engineered Churn Drivers
![Feature Importance](outputs/figures/04_feature_importance.png)

---

## 📁 Repository Structure

```text
telecom-churn-retention-gci2026/
├── data/
│   └── README.md                   # Instructions for placing train/test datasets
├── docs/
│   └── executive_pitch_outline.md  # 12-slide presentation & business case summary
├── outputs/
│   ├── figures/                    # High-res PNG charts rendered automatically on GitHub
│   │   ├── 01_model_comparison.png
│   │   ├── 02_roi_profit_curve.png
│   │   ├── 03_cumulative_gains_lift.png
│   │   └── 04_feature_importance.png
│   ├── metrics_summary.json        # Model validation metrics & ROI simulation results
│   └── top_3pct_pilot_targets.csv  # Sample scored output with risk tiers & actions
├── src/
│   ├── __init__.py
│   ├── features.py                 # Domain-specific telecom feature engineering
│   ├── generate_plots.py           # Reproducible Matplotlib figure generator
│   ├── roi_optimizer.py            # Profit-curve threshold & top-3% cutoff solver
│   └── train_model.py              # Soft-voting ensemble training & evaluation
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 🚀 Quickstart & Reproducibility

```bash
git clone https://github.com/safarbekhamroyev/telecom-churn-retention-gci2026.git
cd telecom-churn-retention-gci2026
pip install -r requirements.txt

# Train ensemble & export metrics + top-3% target list
python src/train_model.py --demo

# Regenerate all 4 high-resolution charts into outputs/figures/
python src/generate_plots.py
```

---

## 👤 Author

**Safarbek Hamroyev**  
*B.Tech in Artificial Intelligence & Machine Learning (AIML) — Acharya University Uzbekistan*  
*GCI World 2026 Participant (Matsuo & Iwasawa Laboratory)*  
* [![GitHub](https://img.shields.io/badge/GitHub-safarbekhamroyev-181717?logo=github)](https://github.com/safarbekhamroyev)
* [![LinkedIn](https://img.shields.io/badge/LinkedIn-Safarbek%20Hamroyev-0A66C2?logo=linkedin)](https://www.linkedin.com/in/safarbek-hamroyev-1279b7338)

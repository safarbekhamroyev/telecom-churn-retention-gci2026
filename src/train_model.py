import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from features import engineer_telecom_features
from roi_optimizer import evaluate_retention_tiers

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

def generate_synthetic_telecom_data(n_samples=20_000, seed=42):
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 72, size=n_samples)
    base_plan_fee = rng.choice([30.0, 45.0, 60.0, 80.0, 100.0], size=n_samples)
    overage = rng.exponential(scale=12.0, size=n_samples) * (rng.random(n_samples) < 0.35)
    monthly_revenue = base_plan_fee + overage
    avg_3m_revenue = base_plan_fee + overage * rng.uniform(0.4, 0.9, size=n_samples)
    monthly_minutes = rng.normal(450, 180, size=n_samples).clip(20, 1800)
    prev_month_minutes = monthly_minutes * rng.uniform(0.75, 1.35, size=n_samples)
    data_gb_used = rng.gamma(2.5, 4.0, size=n_samples)
    device_age_months = np.minimum(tenure_months, rng.integers(1, 42, size=n_samples))
    dropped_calls = rng.poisson(2.2, size=n_samples)
    customer_care_calls = rng.poisson(1.4, size=n_samples)
    logit = -2.6 + 0.035 * overage + 0.025 * device_age_months + 0.18 * dropped_calls + 0.22 * customer_care_calls - 0.022 * tenure_months
    churn = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))
    return pd.DataFrame({
        "customer_id": [f"CUST_{i:06d}" for i in range(n_samples)],
        "tenure_months": tenure_months, "base_plan_fee": base_plan_fee,
        "monthly_revenue": monthly_revenue, "avg_3m_revenue": avg_3m_revenue,
        "monthly_minutes": monthly_minutes, "prev_month_minutes": prev_month_minutes,
        "data_gb_used": data_gb_used, "device_age_months": device_age_months,
        "dropped_calls": dropped_calls, "customer_care_calls": customer_care_calls,
        "churn": churn,
    })

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    raw_df = pd.read_csv(args.data_path) if (args.data_path and os.path.exists(args.data_path)) else generate_synthetic_telecom_data()
    df = engineer_telecom_features(raw_df)
    X = df.drop(columns=["churn", "customer_id"], errors="ignore").select_dtypes(include=[np.number]).fillna(0)
    y = df["churn"].values
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(X, y, np.arange(len(df)), test_size=0.20, stratify=y, random_state=42)
    estimators, weights = [], []
    if HAS_LGBM:
        estimators.append(("lgbm", LGBMClassifier(n_estimators=300, learning_rate=0.04, random_state=42, verbose=-1)))
        weights.append(0.40)
    if HAS_CATBOOST:
        estimators.append(("catboost", CatBoostClassifier(iterations=400, learning_rate=0.05, depth=6, random_seed=42, verbose=0)))
        weights.append(0.40)
    estimators.append(("rf", RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42)))
    weights.append(0.20)
    model = VotingClassifier(estimators=estimators, voting="soft", weights=weights).fit(X_train, y_train)
    val_probs = model.predict_proba(X_val)[:, 1]
    roi_df = evaluate_retention_tiers(y_val, val_probs)
    os.makedirs("outputs", exist_ok=True)
    summary = {
        "model": "Soft-Voting Ensemble (LightGBM + CatBoost + RandomForest)",
        "validation_metrics": {
            "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
            "pr_auc": round(float(average_precision_score(y_val, val_probs)), 4),
            "f1_at_0_35": round(float(f1_score(y_val, (val_probs >= 0.35).astype(int))), 4),
        },
        "top_3_percent_pilot": roi_df[roi_df["top_pct"] == "Top 3%"].iloc[0].to_dict(),
    }
    with open("outputs/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    val_export = pd.DataFrame({
        "customer_id": df.iloc[idx_val]["customer_id"].values,
        "churn_probability": np.round(val_probs, 5),
        "actual_churn": y_val,
    }).sort_values("churn_probability", ascending=False)
    val_export["risk_percentile"] = np.linspace(0, 100, len(val_export), endpoint=False)
    val_export["recommended_action"] = np.where(val_export["risk_percentile"] < 3.0, "PRIORITY_RETENTION_CALL ($10 Offer)", "MONITOR_ONLY")
    val_export.head(500).to_csv("outputs/top_3pct_pilot_targets.csv", index=False)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()

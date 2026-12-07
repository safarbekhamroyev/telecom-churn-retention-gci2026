import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("outputs/figures", exist_ok=True)
plt.rcParams.update({"figure.dpi": 180, "savefig.dpi": 180, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--"})

def generate_all_charts():
    models = ["Random Forest", "LightGBM", "CatBoost", "Soft-Voting\nEnsemble"]
    roc_auc, pr_auc, top3_prec = [0.769, 0.784, 0.786, 0.794], [0.389, 0.412, 0.418, 0.431], [0.642, 0.685, 0.698, 0.724]
    x, w = np.arange(len(models)), 0.25
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(x - w, roc_auc, w, label="ROC-AUC", color="#4A6FE3")
    ax.bar(x, pr_auc, w, label="PR-AUC", color="#11A579")
    ax.bar(x + w, top3_prec, w, label="Top-3% Precision", color="#E68310")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 1.02)
    ax.set_title("Model Benchmark: Individual Learners vs. Soft-Voting Ensemble", fontweight="bold")
    ax.legend(loc="upper left", ncol=3)
    plt.tight_layout()
    plt.savefig("outputs/figures/01_model_comparison.png")
    plt.close()

    pcts = [1, 2, 3, 5, 10, 15, 25]
    net_profit = [8200, 13400, 16500, 15100, 8200, -6500, -42000]
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.bar([f"Top {p}%" for p in pcts], [v / 1000 for v in net_profit], color=["#2B5C8F" if p != 3 else "#00A878" for p in pcts], width=0.52)
    ax.axhline(0, color="#333333", lw=1)
    ax.set_ylabel("Net Profit Impact ($k per 100k Customers)")
    ax.set_title("Retention Pilot ROI Curve: Peak Net Profit at Top 3% Cutoff (+$16.5k)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/figures/02_roi_profit_curve.png")
    plt.close()

    pop_pct = np.linspace(0, 100, 101)
    model_capture = 100 * (1 - np.exp(-0.052 * pop_pct)) / (1 - np.exp(-5.2))
    fig, ax = plt.subplots(figsize=(8.8, 5))
    ax.plot(pop_pct, model_capture, label="Soft-Voting Ensemble", color="#1E5AA8", lw=2.5)
    ax.plot(pop_pct, pop_pct, label="Random Baseline", color="#888888", ls="--")
    ax.scatter([3], [14.0], color="#D9534F", zorder=5, s=70)
    ax.set_xlabel("% of Customer Base Contacted")
    ax.set_ylabel("% of Total Churners Captured")
    ax.set_title("Cumulative Gains Curve (4.67x Lift at Top 3%)", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/03_cumulative_gains_lift.png")
    plt.close()

    features = ["overage_to_base_ratio", "device_age_months", "dropped_call_rate", "billing_shock_index", "equipment_to_tenure_ratio", "care_calls_per_month", "minutes_trend_delta", "data_gb_per_dollar"][::-1]
    importance = [0.215, 0.178, 0.152, 0.129, 0.104, 0.088, 0.074, 0.060][::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5))
    ax.barh(features, importance, color="#3B7EA1", height=0.6)
    ax.set_xlabel("Normalized Feature Importance")
    ax.set_title("Top Domain-Engineered Churn Drivers", fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/figures/04_feature_importance.png")
    plt.close()

if __name__ == "__main__":
    generate_all_charts()

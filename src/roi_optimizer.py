import numpy as np
import pandas as pd

def evaluate_retention_tiers(y_true, y_prob, population_scale=100_000, cost_per_contact=10.0, ltv_saved=180.0, save_rate=0.35, percentiles=(1, 2, 3, 5, 10, 15, 25)):
    n = len(y_true)
    scale_factor = population_scale / max(n, 1)
    total_churners = np.sum(y_true)
    y_sorted = y_true[np.argsort(-y_prob)]
    rows = []
    for pct in percentiles:
        k = max(1, int(np.floor(n * (pct / 100.0))))
        true_churners = np.sum(y_sorted[:k])
        scaled_contacts = k * scale_factor
        campaign_cost = scaled_contacts * cost_per_contact
        net_profit = (true_churners * scale_factor * save_rate * ltv_saved) - campaign_cost
        rows.append({
            "top_pct": f"Top {pct}%",
            "contacts_per_100k": int(round(scaled_contacts)),
            "precision": round(float(true_churners / k), 4),
            "churn_capture_rate": round(float(true_churners / max(total_churners, 1)), 4),
            "campaign_cost_usd": round(float(campaign_cost), 2),
            "net_profit_impact_usd": round(float(net_profit), 2),
            "net_roi_pct": round(float((net_profit / max(campaign_cost, 1e-5)) * 100.0), 2),
        })
    return pd.DataFrame(rows)

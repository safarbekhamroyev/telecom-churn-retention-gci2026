import numpy as np
import pandas as pd

def engineer_telecom_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    eps = 1e-5
    if {"monthly_revenue", "base_plan_fee"}.issubset(data.columns):
        data["overage_amount"] = (data["monthly_revenue"] - data["base_plan_fee"]).clip(lower=0)
        data["overage_to_base_ratio"] = data["overage_amount"] / (data["base_plan_fee"] + eps)
        data["billing_shock_index"] = data["monthly_revenue"] / (data.get("avg_3m_revenue", data["monthly_revenue"]) + eps)
    if {"monthly_minutes", "monthly_revenue"}.issubset(data.columns):
        data["minutes_per_dollar"] = data["monthly_minutes"] / (data["monthly_revenue"] + eps)
    if {"data_gb_used", "monthly_revenue"}.issubset(data.columns):
        data["data_gb_per_dollar"] = data["data_gb_used"] / (data["monthly_revenue"] + eps)
    if {"monthly_minutes", "prev_month_minutes"}.issubset(data.columns):
        data["minutes_trend_delta"] = data["monthly_minutes"] - data["prev_month_minutes"]
    if {"device_age_months", "tenure_months"}.issubset(data.columns):
        data["equipment_to_tenure_ratio"] = data["device_age_months"] / (data["tenure_months"] + 1.0)
        data["upgrade_eligibility_flag"] = (data["device_age_months"] >= 20).astype(int)
    if {"dropped_calls", "monthly_minutes"}.issubset(data.columns):
        data["dropped_call_rate"] = data["dropped_calls"] / (data["monthly_minutes"] + 1.0)
    if {"customer_care_calls", "tenure_months"}.issubset(data.columns):
        data["care_calls_per_month"] = data["customer_care_calls"] / (data["tenure_months"] + 1.0)
    return data

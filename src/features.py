from __future__ import annotations

import pandas as pd

from src.privacy import add_laplace_noise, bucketize_tenure, drop_direct_identifiers

DIRECT_PII_COLUMNS = ("customer_id", "email")


def build_feature_matrix(
    df: pd.DataFrame,
    privacy_mode: bool = False,
    epsilon: float = 1.5,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build X, y, and protected subgroup series without leaking target/PII."""
    if "churned_90d" not in df.columns:
        raise KeyError("Missing target column 'churned_90d'")

    y = df["churned_90d"].astype(int).copy()
    sensitive_region = df["region"].astype(str).copy()

    # Prevent target leakage: do not feed raw days_since_last_order directly as a shortcut
    # when predicting the 90-day churn label; model activity intensity & tenure instead.
    working = drop_direct_identifiers(df, DIRECT_PII_COLUMNS)
    working = working.drop(columns=["churned_90d", "days_since_last_order"], errors="ignore")

    working["estimated_spend"] = working["orders_count"] * working["avg_order_value"]
    working["orders_per_tenure_month"] = working["orders_count"] / (
        (working["tenure_days"] / 30.0).clip(lower=1.0)
    )

    if privacy_mode:
        working["estimated_spend"] = add_laplace_noise(
            working["estimated_spend"],
            sensitivity=250.0,
            epsilon=epsilon,
            seed=seed,
        )
        working["avg_order_value"] = add_laplace_noise(
            working["avg_order_value"],
            sensitivity=80.0,
            epsilon=epsilon + 0.5,
            seed=seed + 1,
        )

    working = bucketize_tenure(working, tenure_col="tenure_days")
    features = pd.get_dummies(working, columns=["region", "tenure_band"], drop_first=False)
    return features, y, sensitive_region

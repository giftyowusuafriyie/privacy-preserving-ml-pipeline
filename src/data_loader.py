from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "customer_id",
    "email",
    "region",
    "tenure_days",
    "orders_count",
    "avg_order_value",
    "days_since_last_order",
    "churned_90d",
]


def generate_synthetic_retail_data(
    n_customers: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic synthetic retail records with PII and subgroup structure."""
    if n_customers < 10:
        raise ValueError("n_customers must be at least 10")

    rng = np.random.default_rng(seed)
    regions = np.array(["Accra", "Kumasi", "Takoradi", "Tamale"])
    region_probs = np.array([0.45, 0.25, 0.18, 0.12])

    customer_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]
    emails = [f"user{i}@example.org" for i in range(1, n_customers + 1)]
    region = rng.choice(regions, size=n_customers, p=region_probs)
    tenure_days = rng.integers(15, 730, size=n_customers)
    orders_count = rng.poisson(lam=5.2, size=n_customers) + 1
    avg_order_value = np.round(rng.lognormal(mean=4.1, sigma=0.55, size=n_customers), 2)
    days_since_last_order = rng.integers(1, 210, size=n_customers)

    # Latent churn probability combines recency pressure with mild subgroup variance.
    region_bias = np.where(region == "Tamale", 0.08, np.where(region == "Accra", -0.04, 0.0))
    logits = (
        -1.1
        + 0.018 * (days_since_last_order - 90)
        - 0.14 * (orders_count - 5)
        + region_bias
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logits))
    churned_90d = (rng.random(n_customers) < churn_prob).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "email": emails,
            "region": region,
            "tenure_days": tenure_days,
            "orders_count": orders_count,
            "avg_order_value": avg_order_value,
            "days_since_last_order": days_since_last_order,
            "churned_90d": churned_90d,
        }
    )
    return validate_schema(df)


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure required columns and non-null target values exist."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if df["churned_90d"].isna().any():
        raise ValueError("Target column 'churned_90d' contains missing values")
    return df.copy()


def save_raw_dataset(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist raw dataset outside Git tracking."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validate_schema(df).to_csv(output_path, index=False)
    return output_path


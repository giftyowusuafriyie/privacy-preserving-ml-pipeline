from __future__ import annotations

import numpy as np
import pandas as pd


def drop_direct_identifiers(
    df: pd.DataFrame,
    columns: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Remove direct identifier columns and guarantee none remain."""
    cleaned = df.drop(columns=list(columns), errors="ignore").copy()
    leaked = [col for col in columns if col in cleaned.columns]
    if leaked:
        raise ValueError(f"Direct identifiers still present: {leaked}")
    return cleaned


def bucketize_tenure(df: pd.DataFrame, tenure_col: str = "tenure_days") -> pd.DataFrame:
    """Convert raw tenure in days into coarse bands to reduce re-identification risk."""
    if tenure_col not in df.columns:
        raise KeyError(f"Missing tenure column: {tenure_col}")

    out = df.copy()
    out["tenure_band"] = pd.cut(
        out[tenure_col],
        bins=[-1, 30, 90, 180, 365, float("inf")],
        labels=["0-30d", "31-90d", "91-180d", "181-365d", "365d+"],
    ).astype(str)
    return out.drop(columns=[tenure_col])


def compute_k_anonymity(df: pd.DataFrame, quasi_cols: list[str]) -> dict[str, int]:
    """Compute k-anonymity metrics across quasi-identifier equivalence classes."""
    if not quasi_cols:
        raise ValueError("quasi_cols must not be empty")
    missing = [col for col in quasi_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing quasi-identifier columns: {missing}")

    group_sizes = df.groupby(quasi_cols, dropna=False, observed=False).size()
    min_k = int(group_sizes.min()) if not group_sizes.empty else 0
    vulnerable_records = int(group_sizes[group_sizes < 5].sum()) if not group_sizes.empty else 0
    return {
        "min_k": min_k,
        "num_groups": int(len(group_sizes)),
        "vulnerable_records_k5": vulnerable_records,
    }


def add_laplace_noise(
    series: pd.Series,
    sensitivity: float,
    epsilon: float,
    seed: int = 42,
) -> pd.Series:
    """Apply calibrated Laplace noise to a numeric series for DP ablation."""
    if sensitivity <= 0 or epsilon <= 0:
        raise ValueError("sensitivity and epsilon must be positive numbers")

    scale = sensitivity / epsilon
    rng = np.random.default_rng(seed)
    noise = rng.laplace(loc=0.0, scale=scale, size=len(series))
    return series.astype(float) + noise


from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import generate_synthetic_retail_data
from src.features import build_feature_matrix
from src.privacy import bucketize_tenure, compute_k_anonymity, drop_direct_identifiers


@dataclass
class RunResult:
    mode: str
    epsilon: float | None
    roc_auc: float
    f1: float
    min_k: int
    vulnerable_records_k5: int
    y_test: np.ndarray
    y_pred: np.ndarray
    y_prob: np.ndarray
    regions_test: pd.Series


def _fit_and_eval(
    df: pd.DataFrame,
    mode: str,
    privacy_mode: bool,
    epsilon: float | None = None,
    seed: int = 42,
) -> RunResult:
    X, y, regions = build_feature_matrix(
        df,
        privacy_mode=privacy_mode,
        epsilon=epsilon if epsilon is not None else 1.5,
        seed=seed,
    )

    X_train, X_test, y_train, y_test, reg_train, reg_test = train_test_split(
        X,
        y,
        regions,
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Check k-anonymity on the test cohort using coarse quasi-identifiers.
    cohort_df = df.loc[X_test.index, ["region", "tenure_days"]].copy()
    cohort_df = bucketize_tenure(cohort_df, "tenure_days")
    cohort_df = drop_direct_identifiers(cohort_df, [])
    k_stats = compute_k_anonymity(cohort_df, ["region", "tenure_band"])

    return RunResult(
        mode=mode,
        epsilon=epsilon,
        roc_auc=float(roc_auc_score(y_test, y_prob)),
        f1=float(f1_score(y_test, y_pred, zero_division=0)),
        min_k=k_stats["min_k"],
        vulnerable_records_k5=k_stats["vulnerable_records_k5"],
        y_test=y_test.to_numpy(),
        y_pred=y_pred,
        y_prob=y_prob,
        regions_test=reg_test.reset_index(drop=True),
    )


def run_ablation(
    n_customers: int = 400,
    epsilons: tuple[float, ...] = (0.8, 1.5, 4.0),
    seed: int = 42,
) -> tuple[RunResult, list[RunResult]]:
    df = generate_synthetic_retail_data(n_customers=n_customers, seed=seed)
    baseline = _fit_and_eval(df, mode="baseline", privacy_mode=False, epsilon=None, seed=seed)
    private_runs = [
        _fit_and_eval(
            df,
            mode=f"dp_eps_{eps}",
            privacy_mode=True,
            epsilon=eps,
            seed=seed,
        )
        for eps in epsilons
    ]
    return baseline, private_runs

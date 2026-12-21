from __future__ import annotations

import numpy as np
import pandas as pd

from src.train import RunResult


def compute_subgroup_fairness(result: RunResult) -> pd.DataFrame:
    """Compute TPR, FPR, and selection rate across regions for a given run."""
    records: list[dict[str, float | str | int]] = []
    y_true = result.y_test
    y_pred = result.y_pred
    regions = result.regions_test.to_numpy()

    for reg in sorted(np.unique(regions)):
        mask = regions == reg
        yt = y_true[mask]
        yp = y_pred[mask]

        pos = yt == 1
        neg = yt == 0
        tpr = float(np.mean(yp[pos] == 1)) if np.any(pos) else 0.0
        fpr = float(np.mean(yp[neg] == 1)) if np.any(neg) else 0.0

        records.append(
            {
                "mode": result.mode,
                "region": str(reg),
                "n": int(mask.sum()),
                "selection_rate": float(np.mean(yp)),
                "tpr": tpr,
                "fpr": fpr,
            }
        )

    return pd.DataFrame(records)


def summarize_ablation(
    baseline: RunResult,
    private_runs: list[RunResult],
) -> pd.DataFrame:
    """Summarize utility-privacy-fairness trade-offs across runs."""
    all_runs = [baseline, *private_runs]
    rows: list[dict[str, float | str | int | None]] = []

    for run in all_runs:
        fairness = compute_subgroup_fairness(run)
        tpr_gap = float(fairness["tpr"].max() - fairness["tpr"].min())
        fpr_gap = float(fairness["fpr"].max() - fairness["fpr"].min())

        rows.append(
            {
                "mode": run.mode,
                "epsilon": run.epsilon,
                "roc_auc": round(run.roc_auc, 4),
                "auc_delta_vs_baseline": round(run.roc_auc - baseline.roc_auc, 4),
                "f1": round(run.f1, 4),
                "min_k": run.min_k,
                "vulnerable_k5": run.vulnerable_records_k5,
                "tpr_gap_max": round(tpr_gap, 4),
                "fpr_gap_max": round(fpr_gap, 4),
            }
        )

    return pd.DataFrame(rows)


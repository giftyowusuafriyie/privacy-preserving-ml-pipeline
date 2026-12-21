from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from src.audit import compute_subgroup_fairness, summarize_ablation
from src.train import run_ablation


def generate_report(
    output_dir: Path = Path("data/processed"),
    n_customers: int = 400,
    epsilons: tuple[float, ...] = (0.8, 1.5, 4.0),
    seed: int = 42,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline, private_runs = run_ablation(
        n_customers=n_customers,
        epsilons=epsilons,
        seed=seed,
    )
    summary_df = summarize_ablation(baseline, private_runs)

    fairness_frames = [compute_subgroup_fairness(baseline)]
    for run in private_runs:
        fairness_frames.append(compute_subgroup_fairness(run))
    fairness_df = pd.concat(fairness_frames, ignore_index=True)

    json_path = output_dir / "audit_summary.json"
    md_path = output_dir / "audit_report.md"
    chart_path = output_dir / "utility_vs_privacy.png"

    payload = {
        "n_customers": n_customers,
        "seed": seed,
        "summary": summary_df.to_dict(orient="records"),
        "subgroup_fairness": fairness_df.to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# Privacy-Preserving ML Pipeline — Audit Report",
        "",
        "## Utility, Privacy & Fairness Summary",
        summary_df.to_markdown(index=False),
        "",
        "## Regional Fairness Breakdown",
        fairness_df.to_markdown(index=False),
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(summary_df["mode"], summary_df["roc_auc"], marker="o", label="ROC-AUC")
    ax.plot(summary_df["mode"], summary_df["tpr_gap_max"], marker="s", label="Max TPR Gap")
    ax.set_title("Baseline vs. DP Ablation: Utility & Fairness")
    ax.set_xlabel("Pipeline Mode")
    ax.set_ylabel("Score / Gap")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    return {
        "json": json_path,
        "markdown": md_path,
        "chart": chart_path,
    }


if __name__ == "__main__":
    paths = generate_report()
    for label, path in paths.items():
        print(f"{label}: {path}")

        
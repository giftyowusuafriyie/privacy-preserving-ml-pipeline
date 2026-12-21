<<<<<<< HEAD
# privacy-preserving-ml-pipeline
=======
# Privacy-Preserving ML Pipeline

A modular Python repository comparing a baseline retail churn classifier against privacy-preserving configurations using direct PII removal, quasi-identifier bucketing, `k`-anonymity checks, and calibrated Laplace noise—paired with regional fairness auditing and automated unit tests.

## Architecture

- `src/data_loader.py` — Deterministic synthetic retail generator, schema validation, and dataset persistence.
- `src/privacy.py` — Direct PII scrubbing, tenure bucketing, `k`-anonymity checks, and Laplace noise perturbation.
- `src/features.py` — Leakage-safe feature engineering (excludes `days_since_last_order` and direct identifiers).
- `src/train.py` — Stratified train/test split, scikit-learn pipeline training, and baseline vs. DP ablation runs.
- `src/audit.py` — Subgroup TPR, FPR, selection rate, and disparity gap summaries across regions.
- `src/report.py` — Exports `audit_summary.json`, `audit_report.md`, and `utility_vs_privacy.png` to `data/processed/`.
- `tests/test_pipeline.py` — Unit and ablation tests covering privacy guards, leakage prevention, and fairness summaries.
- `MODEL_CARD.md` — Intended use, privacy controls, governance limits, and fairness monitoring notes.

## Quickstart

```powershell
python -m unittest discover -s tests -v
python -m src.report
>>>>>>> ea70ee8 (Build privacy-preserving ML pipeline with fairness audit and tests)

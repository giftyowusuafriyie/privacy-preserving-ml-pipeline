# Model Card: Privacy-Preserving Churn Classifier

## Intended Use
Portfolio and research prototype demonstrating trade-offs between predictive utility (ROC-AUC, F1), privacy controls (direct PII removal, tenure bucketing, k-anonymity checks, Laplace noise), and regional subgroup fairness on synthetic retail churn data. Not intended for production credit, hiring, or automated account-termination decisions.

## Data & Leakage Controls
- Uses deterministic synthetic retail records (`generate_synthetic_retail_data`).
- Drops direct identifiers (`customer_id`, `email`) before feature construction.
- Excludes `days_since_last_order` from `X` to avoid target leakage into the 90-day churn label.

## Privacy & Governance Limits
- DP noise is applied to engineered spend features for ablation; formal composition across multiple queries is not yet tracked with an accountant (e.g., RDP/Moments).
- Small cohorts in `k`-anonymity checks should be suppressed or generalized further before external sharing.

## Fairness Monitoring
- Tracks True Positive Rate (TPR), False Positive Rate (FPR), and selection rate gaps across regions (`Accra`, `Kumasi`, `Takoradi`, `Tamale`) to catch disparities masked by aggregate accuracy.
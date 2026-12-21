import unittest
import numpy as np
import pandas as pd

from src.audit import summarize_ablation
from src.data_loader import generate_synthetic_retail_data
from src.features import build_feature_matrix
from src.privacy import (
    add_laplace_noise,
    bucketize_tenure,
    compute_k_anonymity,
    drop_direct_identifiers,
)
from src.train import run_ablation


class TestPrivacyModule(unittest.TestCase):
    def setUp(self) -> None:
        self.df = pd.DataFrame(
            {
                "customer_id": ["C1", "C2", "C3", "C4", "C5", "C6"],
                "email": ["a@x.com", "b@x.com", "c@x.com", "d@x.com", "e@x.com", "f@x.com"],
                "region": ["Accra", "Accra", "Accra", "Accra", "Accra", "Kumasi"],
                "tenure_days": [15, 20, 25, 12, 10, 400],
                "spend": [100.0, 120.0, 90.0, 110.0, 105.0, 500.0],
            }
        )

    def test_drop_direct_identifiers_removes_pii(self) -> None:
        cleaned = drop_direct_identifiers(self.df, ["customer_id", "email"])
        self.assertNotIn("customer_id", cleaned.columns)
        self.assertNotIn("email", cleaned.columns)
        self.assertIn("region", cleaned.columns)

    def test_bucketize_tenure_replaces_raw_column(self) -> None:
        bucketed = bucketize_tenure(self.df, "tenure_days")
        self.assertNotIn("tenure_days", bucketed.columns)
        self.assertIn("tenure_band", bucketed.columns)
        self.assertEqual(bucketed.loc[0, "tenure_band"], "0-30d")

    def test_compute_k_anonymity_flags_small_groups(self) -> None:
        bucketed = bucketize_tenure(self.df, "tenure_days")
        metrics = compute_k_anonymity(bucketed, ["region", "tenure_band"])
        self.assertEqual(metrics["min_k"], 1)
        self.assertEqual(metrics["vulnerable_records_k5"], 1)

    def test_add_laplace_noise_is_deterministic_with_seed(self) -> None:
        n1 = add_laplace_noise(self.df["spend"], sensitivity=50.0, epsilon=1.0, seed=42)
        n2 = add_laplace_noise(self.df["spend"], sensitivity=50.0, epsilon=1.0, seed=42)
        np.testing.assert_allclose(n1.to_numpy(), n2.to_numpy())


class TestFeaturesAndAblation(unittest.TestCase):
    def setUp(self) -> None:
        self.retail_df = generate_synthetic_retail_data(n_customers=200, seed=42)

    def test_build_feature_matrix_prevents_pii_and_target_leakage(self) -> None:
        X, y, regions = build_feature_matrix(self.retail_df, privacy_mode=False)
        for forbidden in ("customer_id", "email", "churned_90d", "days_since_last_order"):
            self.assertNotIn(forbidden, X.columns)
        self.assertEqual(len(X), len(self.retail_df))
        self.assertEqual(len(y), len(self.retail_df))
        self.assertEqual(len(regions), len(self.retail_df))

    def test_privacy_mode_perturbs_spend_features(self) -> None:
        X_base, _, _ = build_feature_matrix(self.retail_df, privacy_mode=False, seed=42)
        X_priv, _, _ = build_feature_matrix(
            self.retail_df, privacy_mode=True, epsilon=1.5, seed=42
        )
        self.assertEqual(X_base.shape, X_priv.shape)
        self.assertFalse(np.allclose(X_base["estimated_spend"], X_priv["estimated_spend"]))

    def test_run_ablation_and_fairness_summary(self) -> None:
        baseline, private_runs = run_ablation(n_customers=200, epsilons=(1.5,), seed=42)
        self.assertGreater(baseline.roc_auc, 0.5)
        self.assertLessEqual(baseline.roc_auc, 1.0)
        self.assertEqual(len(private_runs), 1)

        summary = summarize_ablation(baseline, private_runs)
        self.assertEqual(len(summary), 2)
        self.assertEqual(list(summary["mode"]), ["baseline", "dp_eps_1.5"])
        self.assertTrue(np.isfinite(summary["tpr_gap_max"]).all())
        self.assertTrue(np.isfinite(summary["fpr_gap_max"]).all())


if __name__ == "__main__":
    unittest.main()

    
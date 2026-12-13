"""Unit tests for experimental validity and CUPED checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ab_checks import check_srm, compute_covariate_balance, estimate_ate, estimate_cuped_ate


def test_check_srm_balanced_and_skewed() -> None:
    rng = np.random.default_rng(7)
    balanced_df = pd.DataFrame(
        {"segment": rng.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], size=9000)}
    )
    res_ok = check_srm(balanced_df, group_col="segment")
    assert res_ok["passed"] is True
    assert res_ok["p_value"] >= 0.01

    skewed_df = pd.DataFrame(
        {"segment": ["No E-Mail"] * 5000 + ["Mens E-Mail"] * 2000 + ["Womens E-Mail"] * 2000}
    )
    res_bad = check_srm(skewed_df, group_col="segment")
    assert res_bad["passed"] is False
    assert res_bad["p_value"] < 0.01


def test_compute_covariate_balance() -> None:
    rng = np.random.default_rng(11)
    n = 2000
    t = rng.integers(0, 2, size=n)
    X_bal = pd.DataFrame(
        {
            "balanced_feat": rng.normal(0.0, 1.0, size=n),
            "imbalanced_feat": rng.normal(0.0, 1.0, size=n) + 0.8 * t,
        }
    )
    bal_df = compute_covariate_balance(X_bal, t)
    row_bal = bal_df.loc[bal_df["feature"] == "balanced_feat"].iloc[0]
    row_imb = bal_df.loc[bal_df["feature"] == "imbalanced_feat"].iloc[0]
    assert bool(row_bal["balanced"]) is True
    assert bool(row_imb["balanced"]) is False
    assert row_imb["abs_smd"] > 0.5


def test_estimate_ate_and_cuped_variance_reduction() -> None:
    rng = np.random.default_rng(42)
    n = 5000
    x = rng.normal(0.0, 1.0, size=n)
    t = rng.integers(0, 2, size=n)
    noise = rng.normal(0.0, 0.2, size=n)
    # Outcome strongly explained by pre-experiment covariate x
    y = 2.0 * x + 0.5 * t + noise

    ate_res = estimate_ate(y, t)
    cuped_res = estimate_cuped_ate(y, t, pd.DataFrame({"x": x}))

    assert abs(ate_res["ate"] - 0.5) < 0.15
    assert abs(cuped_res["cuped_ate"] - 0.5) < 0.05
    assert cuped_res["cuped_se"] < cuped_res["raw_se"]
    assert cuped_res["variance_reduction_pct"] > 70.0

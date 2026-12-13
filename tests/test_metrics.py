"""Unit tests for Qini curves, decile tables, ROI simulation, and IPW evaluation."""

from __future__ import annotations

import numpy as np

from src.metrics import (
    ipw_policy_value,
    qini_auc_score,
    qini_curve,
    simulate_campaign_roi,
    uplift_at_k,
    uplift_by_decile,
)


def test_qini_ordering_perfect_vs_random_vs_inverted() -> None:
    rng = np.random.default_rng(123)
    n = 4000
    t = rng.integers(0, 2, size=n)
    true_cate = rng.uniform(-0.1, 0.4, size=n)
    prob = np.clip(0.15 + t * true_cate, 0.01, 0.99)
    y = rng.binomial(1, prob)

    good_scores = true_cate
    rand_scores = rng.normal(0.0, 1.0, size=n)
    inv_scores = -true_cate

    q_good = qini_auc_score(y, good_scores, t)
    q_rand = qini_auc_score(y, rand_scores, t)
    q_inv = qini_auc_score(y, inv_scores, t)

    curve = qini_curve(y, good_scores, t)
    assert curve["frac"].iloc[0] == 0.0
    assert curve["frac"].iloc[-1] == 1.0
    assert q_good["qini_area"] > q_rand["qini_area"] > q_inv["qini_area"]
    assert q_good["qini_coeff"] > 0.0
    assert uplift_at_k(y, good_scores, t, k=0.25) > uplift_at_k(y, inv_scores, t, k=0.25)


def test_uplift_by_decile_and_roi_simulation() -> None:
    rng = np.random.default_rng(99)
    n = 2000
    t = rng.integers(0, 2, size=n)
    cate = np.linspace(0.3, -0.1, n)
    rng.shuffle(cate)
    y_visit = rng.binomial(1, np.clip(0.1 + t * cate, 0.01, 0.99))
    y_conv = y_visit * rng.binomial(1, 0.2, size=n)
    y_spend = y_conv * 100.0

    dec_df = uplift_by_decile(y_visit, cate, t, n_bins=10)
    assert len(dec_df) == 10
    assert dec_df["observed_uplift"].iloc[0] > dec_df["observed_uplift"].iloc[-1]

    roi_df = simulate_campaign_roi(
        y_visit, y_conv, y_spend, cate, t, cost_per_email=0.5, margin_rate=0.4
    )
    assert len(roi_df) == 20
    assert roi_df["targeted_users"].iloc[-1] == n
    assert np.isclose(roi_df["campaign_cost"].iloc[-1], n * 0.5)


def test_ipw_policy_value_unbiased_on_rct() -> None:
    rng = np.random.default_rng(2024)
    n = 12000
    x = rng.integers(0, 2, size=n)
    arms = rng.choice(["control", "mens_email", "womens_email"], size=n)
    # True best arm is mens_email when x==1 (y~0.4), womens_email when x==0 (y~0.4)
    prob = np.where(
        (x == 1) & (arms == "mens_email"),
        0.40,
        np.where((x == 0) & (arms == "womens_email"), 0.40, 0.10),
    )
    y = rng.binomial(1, prob)
    opt_rec = np.where(x == 1, "mens_email", "womens_email")

    props = {"control": 1 / 3, "mens_email": 1 / 3, "womens_email": 1 / 3}
    opt_val = ipw_policy_value(y, arms, opt_rec, props, n_bootstrap=50)
    mens_val = ipw_policy_value(y, arms, np.full(n, "mens_email"), props, n_bootstrap=50)

    assert abs(opt_val["policy_value"] - 0.40) < 0.04
    assert opt_val["policy_value"] > mens_val["policy_value"] + 0.10

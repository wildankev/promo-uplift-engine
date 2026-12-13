"""Synthetic CATE recovery and MultiTreatmentRecommender tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import (
    DRLearner,
    MultiTreatmentRecommender,
    SLearner,
    TLearner,
    XLearner,
)


def _make_synthetic_rct(n: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x1": rng.normal(0.0, 1.0, size=n),
            "x2": rng.normal(0.0, 1.0, size=n),
            "x3": rng.integers(0, 2, size=n).astype(float),
        }
    )
    t = rng.integers(0, 2, size=n)
    true_cate = 0.25 * np.tanh(X["x1"].to_numpy()) + 0.10 * X["x3"].to_numpy()
    base_prob = 0.20 + 0.08 * np.tanh(X["x2"].to_numpy())
    prob = np.clip(base_prob + t * true_cate, 0.02, 0.98)
    y = rng.binomial(1, prob)
    return X, t, y, true_cate


def test_meta_learners_recover_heterogeneous_cate() -> None:
    X, t, y, true_cate = _make_synthetic_rct(n=4000, seed=42)
    X_train, X_test = X.iloc[:2800], X.iloc[2800:]
    t_train = t[:2800]
    y_train = y[:2800]
    cate_test = true_cate[2800:]

    fast_params = {"n_estimators": 60, "max_depth": 3, "min_child_samples": 40}
    for cls in (SLearner, TLearner, XLearner, DRLearner):
        model = cls(random_state=42, lgbm_params=fast_params)
        model.fit(X_train, t_train, y_train)
        preds = model.predict_cate(X_test)
        assert len(preds) == len(X_test)
        corr = float(np.corrcoef(preds, cate_test)[0, 1])
        assert corr > 0.35, f"{cls.name} failed CATE recovery (corr={corr:.3f})"


def test_multi_treatment_recommender_selects_right_arm() -> None:
    rng = np.random.default_rng(77)
    n = 4500
    X = pd.DataFrame(
        {
            "is_mens": rng.integers(0, 2, size=n).astype(float),
            "noise": rng.normal(0.0, 1.0, size=n),
        }
    )
    arms = rng.choice(["control", "mens_email", "womens_email"], size=n)
    prob = np.where(
        (X["is_mens"] == 1.0) & (arms == "mens_email"),
        0.45,
        np.where((X["is_mens"] == 0.0) & (arms == "womens_email"), 0.45, 0.12),
    )
    y = rng.binomial(1, prob)

    rec = MultiTreatmentRecommender(random_state=42)
    rec.fit(X, arms, y)

    probe = pd.DataFrame({"is_mens": [1.0, 0.0], "noise": [0.0, 0.0]})
    out = rec.predict_arm_cates(probe)
    assert out.loc[0, "recommended_arm"] == "mens_email"
    assert out.loc[1, "recommended_arm"] == "womens_email"

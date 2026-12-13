"""SHAP explainability for CATE (uplift) estimators."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import r2_score


def compute_cate_shap(
    cate_model: Any,
    X_sample: pd.DataFrame,
    feature_names: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute SHAP values explaining predicted CATE, directly or via high-fidelity surrogate."""
    cols = list(feature_names or X_sample.columns)
    X_df = X_sample[cols].copy()
    cate_preds = np.asarray(cate_model.predict_cate(X_df), dtype=float)

    surrogate_r2 = 1.0
    used_surrogate = False

    if hasattr(cate_model, "cate_model_") and cate_model.cate_model_ is not None:
        tree_model = cate_model.cate_model_
    else:
        used_surrogate = True
        tree_model = LGBMRegressor(
            n_estimators=200,
            max_depth=5,
            num_leaves=31,
            learning_rate=0.05,
            min_child_samples=30,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        tree_model.fit(X_df, cate_preds)
        surrogate_preds = tree_model.predict(X_df)
        surrogate_r2 = float(r2_score(cate_preds, surrogate_preds))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        explainer = shap.TreeExplainer(tree_model)
        shap_vals = explainer.shap_values(X_df)

    shap_arr = np.asarray(shap_vals, dtype=float)
    if shap_arr.ndim == 3:
        shap_arr = shap_arr[:, :, 0]

    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.asarray(base_value).ravel()[0])
    else:
        base_value = float(base_value)

    rows = []
    for idx, col in enumerate(cols):
        col_vals = X_df[col].to_numpy(dtype=float)
        sv = shap_arr[:, idx]
        if np.std(col_vals) > 1e-12 and np.std(sv) > 1e-12:
            corr = float(np.corrcoef(col_vals, sv)[0, 1])
        else:
            corr = 0.0
        rows.append(
            {
                "feature": col,
                "mean_abs_shap": float(np.mean(np.abs(sv))),
                "corr_with_cate_shap": corr,
                "direction": "Positive (+)" if corr >= 0 else "Negative (-)",
            }
        )

    global_importance = (
        pd.DataFrame(rows)
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    shap_df = pd.DataFrame(
        shap_arr,
        columns=[f"shap_{c}" for c in cols],
        index=X_df.index,
    )

    return {
        "global_importance": global_importance,
        "shap_values_df": shap_df,
        "base_value": base_value,
        "cate_preds": cate_preds,
        "used_surrogate": used_surrogate,
        "surrogate_r2": surrogate_r2,
    }

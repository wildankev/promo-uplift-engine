"""Experimental validity checks, covariate balance, ATE, and CUPED variance reduction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def check_srm(
    df: pd.DataFrame,
    group_col: str = "segment",
    expected_ratios: dict[str, float] | None = None,
    alpha: float = 0.01,
) -> dict:
    """Run Chi-Square goodness-of-fit test to detect Sample Ratio Mismatch."""
    counts = df[group_col].value_counts()
    if expected_ratios is None:
        groups = sorted(counts.index.tolist())
        expected_ratios = {g: 1.0 / len(groups) for g in groups}
    else:
        groups = list(expected_ratios.keys())
        total_ratio = sum(expected_ratios.values())
        expected_ratios = {g: expected_ratios[g] / total_ratio for g in groups}

    total_n = int(counts.reindex(groups, fill_value=0).sum())
    observed = np.array([int(counts.get(g, 0)) for g in groups], dtype=float)
    expected = np.array([expected_ratios[g] * total_n for g in groups], dtype=float)

    chi2_stat, p_value = stats.chisquare(f_obs=observed, f_exp=expected)
    return {
        "groups": groups,
        "observed_counts": {g: int(o) for g, o in zip(groups, observed)},
        "expected_counts": {g: round(float(e), 2) for g, e in zip(groups, expected)},
        "chi2_stat": float(chi2_stat),
        "p_value": float(p_value),
        "passed": bool(p_value >= alpha),
    }


def compute_covariate_balance(
    X: pd.DataFrame,
    treatment: pd.Series | np.ndarray,
    smd_threshold: float = 0.1,
) -> pd.DataFrame:
    """Compute Standardized Mean Difference (SMD) across pre-treatment covariates."""
    t = np.asarray(treatment, dtype=int)
    treat_mask = t == 1
    ctrl_mask = t == 0

    rows = []
    for col in X.columns:
        vals = X[col].to_numpy(dtype=float)
        vt = vals[treat_mask]
        vc = vals[ctrl_mask]
        mu_t = float(np.mean(vt))
        mu_c = float(np.mean(vc))
        var_t = float(np.var(vt, ddof=1)) if len(vt) > 1 else 0.0
        var_c = float(np.var(vc, ddof=1)) if len(vc) > 1 else 0.0
        pooled_sd = float(np.sqrt((var_t + var_c) / 2.0))
        smd = 0.0 if pooled_sd == 0.0 else (mu_t - mu_c) / pooled_sd
        rows.append(
            {
                "feature": col,
                "mean_treat": mu_t,
                "mean_ctrl": mu_c,
                "smd": float(smd),
                "abs_smd": float(abs(smd)),
                "balanced": bool(abs(smd) < smd_threshold),
            }
        )

    return pd.DataFrame(rows).sort_values("abs_smd", ascending=False).reset_index(drop=True)


def estimate_ate(y: pd.Series | np.ndarray, treatment: pd.Series | np.ndarray) -> dict:
    """Estimate Average Treatment Effect (ATE) with Welch SE and 95% confidence interval."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)

    yt = y_arr[t_arr == 1]
    yc = y_arr[t_arr == 0]
    nt = len(yt)
    nc = len(yc)
    if nt < 2 or nc < 2:
        raise ValueError("Both treatment and control groups must have at least 2 observations.")

    mean_t = float(np.mean(yt))
    mean_c = float(np.mean(yc))
    ate = mean_t - mean_c
    rel_lift = (ate / mean_c * 100.0) if mean_c != 0.0 else 0.0

    var_t = float(np.var(yt, ddof=1))
    var_c = float(np.var(yc, ddof=1))
    se = float(np.sqrt(var_t / nt + var_c / nc))

    if se == 0.0:
        p_value = 1.0 if ate == 0.0 else 0.0
        ci_low, ci_high = ate, ate
    else:
        _, p_value = stats.ttest_ind(yt, yc, equal_var=False)
        ci_low = ate - 1.959963984540054 * se
        ci_high = ate + 1.959963984540054 * se

    return {
        "mean_treat": mean_t,
        "mean_ctrl": mean_c,
        "ate": float(ate),
        "relative_lift_pct": float(rel_lift),
        "se": se,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": float(p_value),
    }


def estimate_cuped_ate(
    y: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    X_covariates: pd.DataFrame | np.ndarray,
) -> dict:
    """Estimate CUPED variance-reduced ATE using pre-experiment covariates."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(treatment, dtype=int)
    X_arr = np.asarray(X_covariates, dtype=float)

    raw = estimate_ate(y_arr, t_arr)

    X_centered = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    y_centered = y_arr - np.mean(y_arr)
    # Ridge-stabilized least squares handles collinear one-hot columns cleanly
    reg = 1e-6 * np.eye(X_centered.shape[1])
    beta_hat = np.linalg.solve(X_centered.T @ X_centered + reg, X_centered.T @ y_centered)
    y_cuped = y_arr - X_centered @ beta_hat

    cuped = estimate_ate(y_cuped, t_arr)
    raw_var = raw["se"] ** 2
    cuped_var = cuped["se"] ** 2
    variance_reduction_pct = (
        (1.0 - cuped_var / raw_var) * 100.0 if raw_var > 0.0 else 0.0
    )

    return {
        "raw_ate": raw["ate"],
        "raw_se": raw["se"],
        "raw_ci_low": raw["ci_low"],
        "raw_ci_high": raw["ci_high"],
        "raw_p_value": raw["p_value"],
        "cuped_ate": cuped["ate"],
        "cuped_se": cuped["se"],
        "cuped_ci_low": cuped["ci_low"],
        "cuped_ci_high": cuped["ci_high"],
        "cuped_p_value": cuped["p_value"],
        "variance_reduction_pct": float(variance_reduction_pct),
    }


def arm_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate core business metrics across experiment arms."""
    order = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
    total_users = len(df)
    grouped = (
        df.groupby("segment", observed=True)
        .agg(
            users=("visit", "size"),
            visit_rate=("visit", "mean"),
            conversion_rate=("conversion", "mean"),
            avg_spend=("spend", "mean"),
            total_spend=("spend", "sum"),
            total_visits=("visit", "sum"),
        )
        .reset_index()
    )
    grouped["share_pct"] = grouped["users"] / total_users * 100.0
    grouped["revenue_per_visitor"] = np.where(
        grouped["total_visits"] > 0,
        grouped["total_spend"] / grouped["total_visits"],
        0.0,
    )
    grouped["order_idx"] = grouped["segment"].map({k: i for i, k in enumerate(order)}).fillna(99)
    grouped = grouped.sort_values("order_idx").drop(columns=["order_idx", "total_visits"])
    return grouped.reset_index(drop=True)

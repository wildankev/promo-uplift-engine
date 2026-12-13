"""Uplift evaluation metrics, 4-quadrant personas, ROI simulation, and IPW off-policy evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

_TRAPEZOID = getattr(np, "trapezoid", None) or np.trapz


def qini_curve(
    y_true: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Compute cumulative Qini curve sorted descending by predicted uplift score."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treatment, dtype=int)
    n = len(y)
    if n == 0:
        raise ValueError("Input arrays cannot be empty.")

    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    t_ord = t[order]

    n_treat = np.cumsum(t_ord == 1).astype(float)
    n_ctrl = np.cumsum(t_ord == 0).astype(float)
    y_treat = np.cumsum(np.where(t_ord == 1, y_ord, 0.0))
    y_ctrl = np.cumsum(np.where(t_ord == 0, y_ord, 0.0))

    raw_gain = y_treat - y_ctrl * (n_treat / np.maximum(n_ctrl, 1.0))
    gain = np.where(n_ctrl == 0, 0.0, raw_gain)
    frac = np.arange(1, n + 1, dtype=float) / float(n)

    total_gain = float(gain[-1])
    frac_full = np.concatenate(([0.0], frac))
    gain_full = np.concatenate(([0.0], gain))
    random_gain = frac_full * total_gain

    return pd.DataFrame(
        {
            "frac": frac_full,
            "gain": gain_full,
            "random_gain": random_gain,
            "n_treat": np.concatenate(([0.0], n_treat)),
            "n_ctrl": np.concatenate(([0.0], n_ctrl)),
        }
    )


def _perfect_qini_auuc(y: np.ndarray, t: np.ndarray, total_gain: float) -> float:
    """Compute theoretical ideal Qini AUUC for binary or continuous outcomes."""
    n = float(len(y))
    is_binary = np.all(np.isin(np.unique(y), [0.0, 1.0]))
    if is_binary:
        n_t_pos = float(np.sum((t == 1) & (y == 1)))
        n_c_pos = float(np.sum((t == 0) & (y == 1)))
        if n_t_pos == 0.0 and n_c_pos == 0.0:
            return 0.0
        f1 = n_t_pos / n
        f2 = max(f1, (n - n_c_pos) / n)
        xs = np.array([0.0, f1, f2, 1.0])
        ys = np.array([0.0, n_t_pos, n_t_pos, total_gain])
        return float(_TRAPEZOID(ys, xs))

    # Continuous fallback: sort treated highest first, control lowest first
    perfect_scores = np.where(t == 1, y, -y)
    order = np.argsort(-perfect_scores, kind="mergesort")
    y_ord = y[order]
    t_ord = t[order]
    n_treat = np.cumsum(t_ord == 1).astype(float)
    n_ctrl = np.cumsum(t_ord == 0).astype(float)
    y_treat = np.cumsum(np.where(t_ord == 1, y_ord, 0.0))
    y_ctrl = np.cumsum(np.where(t_ord == 0, y_ord, 0.0))
    gain = y_treat - y_ctrl * (n_treat / np.maximum(n_ctrl, 1.0))
    frac = np.arange(1, len(y) + 1, dtype=float) / n
    return float(_TRAPEZOID(np.concatenate(([0.0], gain)), np.concatenate(([0.0], frac))))


def qini_auc_score(
    y_true: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
) -> dict:
    """Compute AUUC, random baseline AUUC, net Qini area, and normalized Qini coefficient."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treatment, dtype=int)

    curve = qini_curve(y, s, t)
    auuc = float(_TRAPEZOID(curve["gain"], curve["frac"]))
    random_auuc = float(_TRAPEZOID(curve["random_gain"], curve["frac"]))
    qini_area = auuc - random_auuc

    total_gain = float(curve["gain"].iloc[-1])
    perfect_auuc = _perfect_qini_auuc(y, t, total_gain)
    denom = perfect_auuc - random_auuc
    qini_coeff = float(qini_area / denom) if denom > 1e-12 else 0.0

    return {
        "auuc": auuc,
        "random_auuc": random_auuc,
        "qini_area": float(qini_area),
        "qini_coeff": qini_coeff,
        "total_incremental_gain": total_gain,
    }


def uplift_at_k(
    y_true: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    k: float = 0.30,
) -> float:
    """Compute observed treatment-control outcome difference within the top-k fraction."""
    if not 0.0 < k <= 1.0:
        raise ValueError("k must be in (0, 1].")
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treatment, dtype=int)

    n_top = max(1, int(np.ceil(len(y) * k)))
    order = np.argsort(-s, kind="mergesort")[:n_top]
    y_top = y[order]
    t_top = t[order]

    yt = y_top[t_top == 1]
    yc = y_top[t_top == 0]
    if len(yt) == 0 or len(yc) == 0:
        return 0.0
    return float(np.mean(yt) - np.mean(yc))


def uplift_by_decile(
    y_true: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute observed uplift and predicted CATE across equal-sized score deciles (1 = highest)."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treatment, dtype=int)

    order = np.argsort(-s, kind="mergesort")
    bin_indices = np.array_split(order, n_bins)

    rows = []
    for decile_idx, idx in enumerate(bin_indices, start=1):
        y_b = y[idx]
        t_b = t[idx]
        s_b = s[idx]
        yt = y_b[t_b == 1]
        yc = y_b[t_b == 0]
        treat_rate = float(np.mean(yt)) if len(yt) > 0 else 0.0
        ctrl_rate = float(np.mean(yc)) if len(yc) > 0 else 0.0
        obs_uplift = treat_rate - ctrl_rate
        rows.append(
            {
                "decile": decile_idx,
                "n_total": int(len(idx)),
                "n_treat": int(len(yt)),
                "n_ctrl": int(len(yc)),
                "treat_rate": treat_rate,
                "ctrl_rate": ctrl_rate,
                "observed_uplift": float(obs_uplift),
                "mean_pred_cate": float(np.mean(s_b)),
                "incremental_outcomes": float(obs_uplift * len(idx)),
            }
        )
    return pd.DataFrame(rows)


def segment_four_quadrants(
    y_true: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    cate_scores: pd.Series | np.ndarray,
    baseline_scores: pd.Series | np.ndarray,
    cate_high_quantile: float = 0.65,
    baseline_high_quantile: float = 0.50,
) -> tuple[pd.Series, pd.DataFrame]:
    """Map customers into Persuadables, Sure Things, Lost Causes, and Sleeping Dogs."""
    y = np.asarray(y_true, dtype=float)
    t = np.asarray(treatment, dtype=int)
    cate = np.asarray(cate_scores, dtype=float)
    base = np.asarray(baseline_scores, dtype=float)

    pos_cate = cate[cate > 0]
    cate_thresh = float(np.quantile(pos_cate, cate_high_quantile)) if len(pos_cate) > 0 else 0.0
    base_thresh = float(np.quantile(base, baseline_high_quantile))

    labels = np.empty(len(cate), dtype=object)
    sleeping_mask = cate < 0
    persuadable_mask = (~sleeping_mask) & (cate >= cate_thresh) & (cate > 0)
    sure_mask = (~sleeping_mask) & (~persuadable_mask) & (base >= base_thresh)
    lost_mask = (~sleeping_mask) & (~persuadable_mask) & (~sure_mask)

    labels[sleeping_mask] = "Sleeping Dogs"
    labels[persuadable_mask] = "Persuadables"
    labels[sure_mask] = "Sure Things"
    labels[lost_mask] = "Lost Causes"

    label_series = pd.Series(labels, name="quadrant")
    quad_order = ["Persuadables", "Sure Things", "Lost Causes", "Sleeping Dogs"]
    rows = []
    for quad in quad_order:
        mask = labels == quad
        n_q = int(np.sum(mask))
        if n_q == 0:
            rows.append(
                {
                    "quadrant": quad,
                    "users": 0,
                    "share_pct": 0.0,
                    "mean_pred_cate": 0.0,
                    "mean_baseline_prob": 0.0,
                    "observed_treat_rate": 0.0,
                    "observed_ctrl_rate": 0.0,
                    "observed_uplift": 0.0,
                }
            )
            continue
        yt = y[mask & (t == 1)]
        yc = y[mask & (t == 0)]
        t_rate = float(np.mean(yt)) if len(yt) > 0 else 0.0
        c_rate = float(np.mean(yc)) if len(yc) > 0 else 0.0
        rows.append(
            {
                "quadrant": quad,
                "users": n_q,
                "share_pct": float(n_q / len(cate) * 100.0),
                "mean_pred_cate": float(np.mean(cate[mask])),
                "mean_baseline_prob": float(np.mean(base[mask])),
                "observed_treat_rate": t_rate,
                "observed_ctrl_rate": c_rate,
                "observed_uplift": t_rate - c_rate,
            }
        )

    return label_series, pd.DataFrame(rows)


def simulate_campaign_roi(
    y_visit: pd.Series | np.ndarray,
    y_conv: pd.Series | np.ndarray,
    y_spend: pd.Series | np.ndarray,
    scores: pd.Series | np.ndarray,
    treatment: pd.Series | np.ndarray,
    cost_per_email: float = 0.15,
    margin_rate: float = 0.40,
    fractions: list[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Simulate incremental visits, conversions, revenue, and net profit by top-k target fraction."""
    yv = np.asarray(y_visit, dtype=float)
    yc = np.asarray(y_conv, dtype=float)
    ys = np.asarray(y_spend, dtype=float)
    s = np.asarray(scores, dtype=float)
    t = np.asarray(treatment, dtype=int)

    if fractions is None:
        fractions = np.round(np.linspace(0.05, 1.00, 20), 2)

    order = np.argsort(-s, kind="mergesort")
    n_total = len(s)
    rows = []

    for frac in fractions:
        f = float(frac)
        n_slice = max(1, int(np.round(n_total * f)))
        idx = order[:n_slice]
        t_slice = t[idx]
        treat_mask = t_slice == 1
        ctrl_mask = t_slice == 0

        def _inc(arr: np.ndarray) -> float:
            sub = arr[idx]
            if not np.any(treat_mask) or not np.any(ctrl_mask):
                return 0.0
            return float(n_slice * (np.mean(sub[treat_mask]) - np.mean(sub[ctrl_mask])))

        inc_visits = _inc(yv)
        inc_convs = _inc(yc)
        inc_spend = _inc(ys)

        campaign_cost = float(n_slice * cost_per_email)
        inc_gross_profit = float(inc_spend * margin_rate)
        net_profit = inc_gross_profit - campaign_cost
        roi_pct = (net_profit / campaign_cost * 100.0) if campaign_cost > 0.0 else 0.0

        rows.append(
            {
                "target_fraction": f,
                "target_pct": f * 100.0,
                "targeted_users": int(n_slice),
                "incremental_visits": inc_visits,
                "incremental_conversions": inc_convs,
                "incremental_spend": inc_spend,
                "incremental_gross_profit": inc_gross_profit,
                "campaign_cost": campaign_cost,
                "net_incremental_profit": net_profit,
                "roi_pct": float(roi_pct),
            }
        )

    return pd.DataFrame(rows)


def ipw_policy_value(
    y: pd.Series | np.ndarray,
    arm: pd.Series | np.ndarray,
    recommended_arm: pd.Series | np.ndarray,
    arm_propensities: dict[str, float] | None = None,
    n_bootstrap: int = 300,
    random_state: int = 42,
) -> dict:
    """Estimate off-policy value V(pi) via normalized (Hajek) Inverse Propensity Weighting."""
    y_arr = np.asarray(y, dtype=float)
    arm_arr = np.asarray(arm, dtype=str)
    rec_arr = np.asarray(recommended_arm, dtype=str)

    if arm_propensities is None:
        unique_arms, counts = np.unique(arm_arr, return_counts=True)
        total = float(len(arm_arr))
        arm_propensities = {str(a): float(c / total) for a, c in zip(unique_arms, counts)}

    probs = np.array([arm_propensities[str(a)] for a in arm_arr], dtype=float)
    match = arm_arr == rec_arr
    weights = np.where(match, 1.0 / probs, 0.0)
    weight_sum = float(np.sum(weights))
    value = float(np.sum(weights * y_arr) / weight_sum) if weight_sum > 0.0 else 0.0

    rng = np.random.default_rng(random_state)
    n = len(y_arr)
    boot_vals = []
    for _ in range(n_bootstrap):
        b_idx = rng.integers(0, n, size=n)
        bw = weights[b_idx]
        bw_sum = float(np.sum(bw))
        if bw_sum > 0.0:
            boot_vals.append(float(np.sum(bw * y_arr[b_idx]) / bw_sum))

    ci_low = float(np.percentile(boot_vals, 2.5)) if boot_vals else value
    ci_high = float(np.percentile(boot_vals, 97.5)) if boot_vals else value
    se = float(np.std(boot_vals, ddof=1)) if len(boot_vals) > 1 else 0.0

    return {
        "policy_value": value,
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "matched_samples": int(np.sum(match)),
        "effective_sample_ratio": float(np.mean(match)),
    }

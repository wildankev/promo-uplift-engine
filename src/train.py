"""End-to-end training, evaluation, SHAP explainability, and artifact generation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ab_checks import (
    arm_summary_table,
    check_srm,
    compute_covariate_balance,
    estimate_ate,
    estimate_cuped_ate,
)
from src.config import ARTIFACTS_DIR, RANDOM_STATE
from src.data import build_feature_matrix, load_hillstrom, make_train_test_split
from src.explain import compute_cate_shap
from src.metrics import (
    ipw_policy_value,
    qini_auc_score,
    qini_curve,
    segment_four_quadrants,
    simulate_campaign_roi,
    uplift_at_k,
    uplift_by_decile,
)
from src.models import (
    CausalForestWrapper,
    DRLearner,
    MultiTreatmentRecommender,
    ResponseBaseline,
    SLearner,
    TLearner,
    XLearner,
)


def _downsample_curve(curve: pd.DataFrame, max_points: int = 201) -> pd.DataFrame:
    if len(curve) <= max_points:
        return curve
    idx = np.unique(np.round(np.linspace(0, len(curve) - 1, max_points)).astype(int))
    return curve.iloc[idx].reset_index(drop=True)


def _build_models(random_state: int = RANDOM_STATE) -> list[Any]:
    return [
        ResponseBaseline(random_state=random_state),
        SLearner(random_state=random_state),
        TLearner(random_state=random_state),
        XLearner(random_state=random_state),
        DRLearner(n_splits=5, random_state=random_state),
        CausalForestWrapper(random_state=random_state, n_estimators=200, min_samples_leaf=50),
    ]


def run_pipeline(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, Any]:
    """Run full experimental validation, model benchmarking, SHAP, and policy evaluation."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading Hillstrom dataset...")
    df = load_hillstrom()
    X_full, feature_cols = build_feature_matrix(df)

    print("2/5 Running experimental validity checks (SRM, SMD, ATE, CUPED)...")
    srm_result = check_srm(df, group_col="segment")
    balance_df = compute_covariate_balance(X_full, df["treatment"])
    arm_df = arm_summary_table(df)

    balance_df.to_parquet(artifacts_dir / "covariate_balance.parquet", index=False)
    arm_df.to_parquet(artifacts_dir / "arm_summary.parquet", index=False)

    ate_results = {}
    for outcome in ["visit", "conversion", "spend"]:
        ate_results[outcome] = {
            "raw": estimate_ate(df[outcome], df["treatment"]),
            "cuped": estimate_cuped_ate(df[outcome], df["treatment"], X_full),
        }

    all_qini_curves: list[pd.DataFrame] = []
    all_deciles: list[pd.DataFrame] = []
    benchmarks: dict[str, list[dict[str, Any]]] = {}
    best_model_names: dict[str, str] = {}
    quadrant_summaries: dict[str, list[dict[str, Any]]] = {}
    shap_meta: dict[str, dict[str, Any]] = {}
    roi_highlights: dict[str, dict[str, Any]] = {}

    saved_visit_artifacts: dict[str, Any] = {}
    visit_test_df: pd.DataFrame | None = None
    visit_X_test: pd.DataFrame | None = None

    for outcome in ["visit", "conversion"]:
        print(f"3/5 Training & benchmarking 6 estimators for outcome='{outcome}'...")
        train_df, test_df = make_train_test_split(df, outcome_col=outcome)
        X_train, _ = build_feature_matrix(train_df)
        X_test, _ = build_feature_matrix(test_df)

        y_train = train_df[outcome].to_numpy()
        t_train = train_df["treatment"].to_numpy()
        y_test = test_df[outcome].to_numpy()
        t_test = test_df["treatment"].to_numpy()

        models = _build_models(random_state=RANDOM_STATE)
        outcome_bench: list[dict[str, Any]] = []
        fitted_models: dict[str, Any] = {}
        test_scores: dict[str, np.ndarray] = {}

        for model in models:
            model.fit(X_train, t_train, y_train)
            scores = np.asarray(model.predict_cate(X_test), dtype=float)
            fitted_models[model.name] = model
            test_scores[model.name] = scores

            qini_stats = qini_auc_score(y_test, scores, t_test)
            u20 = uplift_at_k(y_test, scores, t_test, k=0.20)
            u30 = uplift_at_k(y_test, scores, t_test, k=0.30)

            outcome_bench.append(
                {
                    "model": model.name,
                    "is_causal": model.name != "ResponseBaseline",
                    "auuc": qini_stats["auuc"],
                    "random_auuc": qini_stats["random_auuc"],
                    "qini_area": qini_stats["qini_area"],
                    "qini_coeff": qini_stats["qini_coeff"],
                    "uplift_at_20": u20,
                    "uplift_at_30": u30,
                }
            )

            curve = _downsample_curve(qini_curve(y_test, scores, t_test))
            curve["outcome"] = outcome
            curve["model"] = model.name
            all_qini_curves.append(curve)

            dec = uplift_by_decile(y_test, scores, t_test, n_bins=10)
            dec["outcome"] = outcome
            dec["model"] = model.name
            all_deciles.append(dec)

        outcome_bench_sorted = sorted(
            outcome_bench,
            key=lambda r: r["qini_area"],
            reverse=True,
        )
        benchmarks[outcome] = outcome_bench_sorted

        causal_only = [r for r in outcome_bench_sorted if r["is_causal"]]
        best_name = causal_only[0]["model"]
        best_model_names[outcome] = best_name
        best_model = fitted_models[best_name]
        best_scores = test_scores[best_name]
        t_learner = fitted_models["TLearner"]
        baseline_scores = t_learner.predict_baseline(X_test)

        quad_labels, quad_summary_df = segment_four_quadrants(
            y_test,
            t_test,
            best_scores,
            baseline_scores,
        )
        quad_summary_df.to_parquet(artifacts_dir / f"quadrant_summary_{outcome}.parquet", index=False)
        quadrant_summaries[outcome] = quad_summary_df.to_dict(orient="records")

        # Default ROI highlight at $0.15 email cost, 40% gross margin
        roi_best = simulate_campaign_roi(
            test_df["visit"],
            test_df["conversion"],
            test_df["spend"],
            best_scores,
            t_test,
            cost_per_email=0.15,
            margin_rate=0.40,
        )
        best_row = roi_best.loc[roi_best["net_incremental_profit"].idxmax()]
        blast_row = roi_best.loc[roi_best["target_fraction"].idxmax()]
        roi_highlights[outcome] = {
            "cost_per_email": 0.15,
            "margin_rate": 0.40,
            "optimal_target_pct": float(best_row["target_pct"]),
            "optimal_net_profit": float(best_row["net_incremental_profit"]),
            "blast_all_net_profit": float(blast_row["net_incremental_profit"]),
            "optimal_roi_pct": float(best_row["roi_pct"]),
            "budget_saved_pct": float(100.0 - best_row["target_pct"]),
        }

        # Stratified 2,000-row SHAP sample
        sample_size = min(2000, len(X_test))
        rng = np.random.default_rng(RANDOM_STATE)
        sample_pos = np.sort(rng.choice(len(X_test), size=sample_size, replace=False))
        X_shap = X_test.iloc[sample_pos].copy()
        shap_res = compute_cate_shap(best_model, X_shap, feature_names=feature_cols, random_state=RANDOM_STATE)
        shap_res["global_importance"].to_parquet(
            artifacts_dir / f"shap_global_{outcome}.parquet", index=False
        )
        shap_sample_df = X_shap.copy()
        shap_sample_df["pred_cate"] = shap_res["cate_preds"]
        shap_sample_df = pd.concat([shap_sample_df, shap_res["shap_values_df"]], axis=1)
        shap_sample_df.to_parquet(artifacts_dir / f"shap_sample_{outcome}.parquet", index=False)
        shap_meta[outcome] = {
            "base_value": shap_res["base_value"],
            "used_surrogate": shap_res["used_surrogate"],
            "surrogate_r2": shap_res["surrogate_r2"],
            "top_features": shap_res["global_importance"].head(5).to_dict(orient="records"),
        }

        eval_df = test_df[
            [
                "recency",
                "history",
                "mens",
                "womens",
                "zip_code",
                "newbie",
                "channel",
                "segment",
                "treatment",
                "treatment_arm",
                "visit",
                "conversion",
                "spend",
            ]
        ].copy()
        eval_df["baseline_prob"] = baseline_scores
        eval_df["quadrant"] = quad_labels.to_numpy()
        for m_name, m_scores in test_scores.items():
            eval_df[f"score_{m_name}"] = m_scores

        if outcome == "visit":
            visit_test_df = test_df
            visit_X_test = X_test
            saved_visit_artifacts = {
                "best_visit_model": best_model,
                "best_visit_model_name": best_name,
                "t_learner_visit": t_learner,
                "feature_columns": feature_cols,
                "cate_high_threshold_visit": float(
                    np.quantile(best_scores[best_scores > 0], 0.65)
                    if np.any(best_scores > 0)
                    else 0.0
                ),
                "baseline_high_threshold_visit": float(np.quantile(baseline_scores, 0.50)),
            }
            # Multi-treatment recommender fitted on visit train split
            print("4/5 Training MultiTreatmentRecommender & running IPW off-policy evaluation...")
            multi_rec = MultiTreatmentRecommender(random_state=RANDOM_STATE)
            multi_rec.fit(X_train, train_df["treatment_arm"], y_train)
            arm_preds = multi_rec.predict_arm_cates(X_test, min_uplift_threshold=0.0)
            eval_df["cate_mens"] = arm_preds["cate_mens"].to_numpy()
            eval_df["cate_womens"] = arm_preds["cate_womens"].to_numpy()
            eval_df["recommended_arm"] = arm_preds["recommended_arm"].to_numpy()
            saved_visit_artifacts["multi_recommender"] = multi_rec

        eval_df.to_parquet(artifacts_dir / f"test_eval_{outcome}.parquet", index=False)

    assert visit_test_df is not None and visit_X_test is not None
    visit_eval_df = pd.read_parquet(artifacts_dir / "test_eval_visit.parquet")
    arm_props = (
        visit_test_df["treatment_arm"].value_counts(normalize=True).to_dict()
    )
    policies = {
        "Personalized Policy": visit_eval_df["recommended_arm"].to_numpy(),
        "Always Mens E-Mail": np.full(len(visit_eval_df), "mens_email"),
        "Always Womens E-Mail": np.full(len(visit_eval_df), "womens_email"),
        "Always No E-Mail": np.full(len(visit_eval_df), "control"),
    }

    ipw_results: dict[str, dict[str, Any]] = {}
    for target_col in ["visit", "spend"]:
        ipw_results[target_col] = {}
        for pol_name, rec_arms in policies.items():
            ipw_results[target_col][pol_name] = ipw_policy_value(
                y=visit_eval_df[target_col].to_numpy(),
                arm=visit_eval_df["treatment_arm"].to_numpy(),
                recommended_arm=rec_arms,
                arm_propensities=arm_props,
                n_bootstrap=300,
                random_state=RANDOM_STATE,
            )

    rec_dist = (
        visit_eval_df["recommended_arm"].value_counts(normalize=True).mul(100.0).to_dict()
    )

    print("5/5 Writing parquet & JSON artifacts...")
    pd.concat(all_qini_curves, ignore_index=True).to_parquet(
        artifacts_dir / "qini_curves.parquet", index=False
    )
    pd.concat(all_deciles, ignore_index=True).to_parquet(
        artifacts_dir / "decile_tables.parquet", index=False
    )
    joblib.dump(saved_visit_artifacts, artifacts_dir / "best_models.joblib")

    summary = {
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(round(len(df) * 0.70)),
            "test_rows": int(round(len(df) * 0.30)),
            "features": feature_cols,
        },
        "srm": srm_result,
        "covariate_balance": {
            "max_abs_smd": float(balance_df["abs_smd"].max()),
            "all_balanced": bool(balance_df["balanced"].all()),
        },
        "arm_summary": arm_df.to_dict(orient="records"),
        "ate": ate_results,
        "best_models": best_model_names,
        "benchmarks": benchmarks,
        "quadrants": quadrant_summaries,
        "roi_highlights": roi_highlights,
        "shap": shap_meta,
        "ipw_policy_evaluation": ipw_results,
        "recommended_arm_share_pct": {str(k): float(v) for k, v in rec_dist.items()},
    }

    (artifacts_dir / "summary_metrics.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    _print_console_summary(summary)
    return summary


def _print_console_summary(summary: dict[str, Any]) -> None:
    print("\n=== EXPERIMENTAL SANITY CHECKS ===")
    srm = summary["srm"]
    print(f"SRM Check: passed={srm['passed']} (chi2={srm['chi2_stat']:.4f}, p={srm['p_value']:.4f})")
    bal = summary["covariate_balance"]
    print(f"Covariate Balance: all_balanced={bal['all_balanced']} (max |SMD|={bal['max_abs_smd']:.4f})")
    for out in ["visit", "conversion", "spend"]:
        raw = summary["ate"][out]["raw"]
        cup = summary["ate"][out]["cuped"]
        print(
            f"ATE [{out}]: {raw['ate']:.5f} (rel +{raw['relative_lift_pct']:.2f}%, p={raw['p_value']:.3e}) | "
            f"CUPED var reduction={cup['variance_reduction_pct']:.2f}%"
        )

    for out in ["visit", "conversion"]:
        print(f"\n=== UPLIFT BENCHMARK ({out.upper()}) | Best: {summary['best_models'][out]} ===")
        for row in summary["benchmarks"][out]:
            print(
                f"  {row['model']:18s} | QiniArea={row['qini_area']:8.2f} | "
                f"QiniCoeff={row['qini_coeff']:7.4f} | AUUC={row['auuc']:8.2f} | "
                f"Uplift@30%={row['uplift_at_30']:.4f}"
            )

    print("\n=== MULTI-TREATMENT IPW OFF-POLICY VALUE (VISIT) ===")
    for pol, res in summary["ipw_policy_evaluation"]["visit"].items():
        print(
            f"  {pol:22s}: {res['policy_value']:.4f} "
            f"(95% CI [{res['ci_low']:.4f}, {res['ci_high']:.4f}])"
        )
    print("\n=== MULTI-TREATMENT IPW OFF-POLICY VALUE (SPEND) ===")
    for pol, res in summary["ipw_policy_evaluation"]["spend"].items():
        print(
            f"  {pol:22s}: ${res['policy_value']:.4f} "
            f"(95% CI [${res['ci_low']:.4f}, ${res['ci_high']:.4f}])"
        )


if __name__ == "__main__":
    run_pipeline()

"""Interactive Streamlit dashboard for the Promo Optimization Engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, CHANNEL_CATEGORIES, ZIP_CATEGORIES
from src.data import build_feature_matrix
from src.metrics import simulate_campaign_roi

st.set_page_config(
    page_title="Promo Optimization Engine | Causal Uplift",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_json_summary() -> dict:
    return json.loads((ARTIFACTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))


@st.cache_data
def load_parquet(name: str) -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS_DIR / name)


@st.cache_resource
def load_models() -> dict:
    return joblib.load(ARTIFACTS_DIR / "best_models.joblib")


def _classify_single_customer(
    cate: float,
    baseline_prob: float,
    cate_high_threshold: float,
    baseline_high_threshold: float,
) -> str:
    if cate < 0:
        return "Sleeping Dogs"
    if cate >= cate_high_threshold and cate > 0:
        return "Persuadables"
    if baseline_prob >= baseline_high_threshold:
        return "Sure Things"
    return "Lost Causes"


def main() -> None:
    if not (ARTIFACTS_DIR / "summary_metrics.json").exists():
        st.error(
            "Artifacts not found. Run `python -m src.train` first to train models and generate artifacts."
        )
        st.stop()

    summary = load_json_summary()
    balance_df = load_parquet("covariate_balance.parquet")
    arm_df = load_parquet("arm_summary.parquet")
    qini_df = load_parquet("qini_curves.parquet")
    deciles_df = load_parquet("decile_tables.parquet")
    models_bundle = load_models()

    with st.sidebar:
        st.title("Promo Uplift Engine")
        st.caption("Causal Inference & Uplift Modeling on Hillstrom RCT (64,000 customers)")
        outcome_choice = st.radio(
            "Primary Evaluation Outcome",
            options=["visit", "conversion"],
            index=0,
            format_func=lambda x: "Site Visit (14.68% avg)" if x == "visit" else "Conversion (0.90% avg)",
        )
        st.divider()
        st.subheader("Causal Glossary")
        st.markdown(
            """
            - **ATE**: Average Treatment Effect across all users.
            - **CATE**: Conditional ATE — individualized causal lift $\\tau(x) = E[Y(1)-Y(0)|X=x]$.
            - **Qini Area**: Area between the model's cumulative uplift curve and random targeting.
            - **Persuadables**: Buy *because* of the email.
            - **Sure Things**: Buy *anyway* without a promo.
            - **Sleeping Dogs**: Negative uplift (promo backfires).
            """
        )

    eval_df = load_parquet(f"test_eval_{outcome_choice}.parquet")
    shap_global_df = load_parquet(f"shap_global_{outcome_choice}.parquet")
    quad_df = load_parquet(f"quadrant_summary_{outcome_choice}.parquet")
    best_model_name = summary["best_models"][outcome_choice]

    st.title("Promo Optimization Engine: Causal Inference & Uplift Modeling")
    st.markdown(
        "Moving from **propensity-to-buy** to **incremental causal uplift (CATE)** "
        "on the Kevin Hillstrom MineThatData 3-arm email experiment."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. A/B Sanity & CUPED",
            "2. Uplift Benchmark & Qini",
            "3. Campaign ROI Simulator",
            "4. SHAP & 4-Quadrant Personas",
            "5. Multi-Treatment Policy",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Executive Summary & A/B Sanity Checks
    # ------------------------------------------------------------------
    with tab1:
        srm = summary["srm"]
        bal = summary["covariate_balance"]
        ate_visit = summary["ate"]["visit"]["raw"]
        cuped_visit = summary["ate"]["visit"]["cuped"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Experiment Users", f"{summary['dataset']['rows']:,}", "70/30 Stratified Split")
        c2.metric(
            "SRM Chi-Square Check",
            "PASSED" if srm["passed"] else "FAILED",
            f"p = {srm['p_value']:.4f}",
        )
        c3.metric(
            "Visit ATE (Email vs Control)",
            f"+{ate_visit['ate'] * 100:.2f} pp",
            f"+{ate_visit['relative_lift_pct']:.1f}% relative lift",
        )
        c4.metric(
            "CUPED Variance Reduction",
            f"{cuped_visit['variance_reduction_pct']:.2f}%",
            f"Max |SMD| = {bal['max_abs_smd']:.4f}",
        )

        col_left, col_right = st.columns([1.15, 1.0])
        with col_left:
            st.subheader("Covariate Balance (Love Plot)")
            bal_plot = balance_df.sort_values("abs_smd", ascending=True)
            fig_bal = px.bar(
                bal_plot,
                x="smd",
                y="feature",
                orientation="h",
                color="balanced",
                color_discrete_map={True: "#1f77b4", False: "#d62728"},
                labels={"smd": "Standardized Mean Difference (SMD)", "feature": "Pre-Treatment Feature"},
            )
            fig_bal.add_vline(x=0.1, line_dash="dash", line_color="gray")
            fig_bal.add_vline(x=-0.1, line_dash="dash", line_color="gray")
            fig_bal.add_vline(x=0.0, line_color="black", line_width=1)
            fig_bal.update_layout(height=420, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_bal, width="stretch")

        with col_right:
            st.subheader("3-Arm Experiment Summary")
            arm_disp = arm_df.copy()
            arm_disp["visit_rate"] = arm_disp["visit_rate"] * 100
            arm_disp["conversion_rate"] = arm_disp["conversion_rate"] * 100
            st.dataframe(
                arm_disp.style.format(
                    {
                        "users": "{:,}",
                        "share_pct": "{:.2f}%",
                        "visit_rate": "{:.2f}%",
                        "conversion_rate": "{:.2f}%",
                        "avg_spend": "${:.2f}",
                        "total_spend": "${:,.2f}",
                        "revenue_per_visitor": "${:.2f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            fig_arm = px.bar(
                arm_disp,
                x="segment",
                y="visit_rate",
                color="segment",
                text=arm_disp["visit_rate"].map(lambda v: f"{v:.2f}%"),
                labels={"segment": "Experiment Arm", "visit_rate": "Visit Rate (%)"},
                title="Visit Rate by Experiment Arm",
            )
            fig_arm.update_layout(height=270, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_arm, width="stretch")

        st.subheader("ATE & CUPED Precision Summary Across Outcomes")
        ate_rows = []
        for out_name in ["visit", "conversion", "spend"]:
            r = summary["ate"][out_name]["raw"]
            c = summary["ate"][out_name]["cuped"]
            ate_rows.append(
                {
                    "outcome": out_name,
                    "control_mean": r["mean_ctrl"],
                    "treated_mean": r["mean_treat"],
                    "ate": r["ate"],
                    "relative_lift_pct": r["relative_lift_pct"],
                    "raw_se": r["se"],
                    "cuped_se": c["cuped_se"],
                    "variance_reduction_pct": c["variance_reduction_pct"],
                    "cuped_p_value": c["cuped_p_value"],
                }
            )
        st.dataframe(
            pd.DataFrame(ate_rows).style.format(
                {
                    "control_mean": "{:.4f}",
                    "treated_mean": "{:.4f}",
                    "ate": "{:.4f}",
                    "relative_lift_pct": "{:.2f}%",
                    "raw_se": "{:.5f}",
                    "cuped_se": "{:.5f}",
                    "variance_reduction_pct": "{:.2f}%",
                    "cuped_p_value": "{:.3e}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # ------------------------------------------------------------------
    # TAB 2: Uplift Model Benchmark & Qini Analysis
    # ------------------------------------------------------------------
    with tab2:
        bench_df = pd.DataFrame(summary["benchmarks"][outcome_choice])
        st.subheader(
            f"Held-Out Test Benchmark ({outcome_choice.title()}) — Best Causal Estimator: {best_model_name}"
        )
        st.dataframe(
            bench_df.style.format(
                {
                    "auuc": "{:.2f}",
                    "random_auuc": "{:.2f}",
                    "qini_area": "{:.2f}",
                    "qini_coeff": "{:.4f}",
                    "uplift_at_20": "{:.4f}",
                    "uplift_at_30": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        qini_sub = qini_df[qini_df["outcome"] == outcome_choice]
        fig_qini = go.Figure()
        for model_name, grp in qini_sub.groupby("model", sort=False):
            dash = "dash" if model_name == "ResponseBaseline" else "solid"
            width = 3 if model_name == best_model_name else 1.8
            fig_qini.add_trace(
                go.Scatter(
                    x=grp["frac"] * 100.0,
                    y=grp["gain"],
                    mode="lines",
                    name=model_name,
                    line=dict(dash=dash, width=width),
                )
            )
        rand_grp = qini_sub[qini_sub["model"] == best_model_name]
        fig_qini.add_trace(
            go.Scatter(
                x=rand_grp["frac"] * 100.0,
                y=rand_grp["random_gain"],
                mode="lines",
                name="Random Targeting",
                line=dict(dash="dot", color="gray", width=2),
            )
        )
        fig_qini.update_layout(
            title=f"Qini Curve Comparison ({outcome_choice.title()} Held-Out Test Set)",
            xaxis_title="Population Targeted (%)",
            yaxis_title="Cumulative Incremental Outcomes",
            height=450,
            hovermode="x unified",
        )
        st.plotly_chart(fig_qini, width="stretch")

        st.subheader("Observed Uplift by Predicted Decile")
        dec_models = bench_df["model"].tolist()
        selected_dec_model = st.selectbox(
            "Inspect Deciles for Model",
            options=dec_models,
            index=dec_models.index(best_model_name) if best_model_name in dec_models else 0,
        )
        dec_sub = deciles_df[
            (deciles_df["outcome"] == outcome_choice) & (deciles_df["model"] == selected_dec_model)
        ].copy()
        dec_sub["uplift_pp"] = dec_sub["observed_uplift"] * 100.0
        dec_sub["sign"] = np.where(dec_sub["uplift_pp"] >= 0, "Positive Uplift", "Negative (Sleeping Dogs)")

        fig_dec = px.bar(
            dec_sub,
            x="decile",
            y="uplift_pp",
            color="sign",
            color_discrete_map={"Positive Uplift": "#2ca02c", "Negative (Sleeping Dogs)": "#d62728"},
            text=dec_sub["uplift_pp"].map(lambda v: f"{v:+.2f} pp"),
            labels={"decile": "Predicted Uplift Decile (1 = Highest)", "uplift_pp": "Observed Uplift (pp)"},
            title=f"Decile Calibration — {selected_dec_model} ({outcome_choice.title()})",
        )
        fig_dec.update_xaxes(dtick=1)
        fig_dec.update_layout(height=360)
        st.plotly_chart(fig_dec, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: Campaign ROI & Budget Simulator
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Interactive Campaign ROI & Budget Optimizer")
        col_s1, col_s2, col_s3 = st.columns(3)
        cost_per_email = col_s1.slider("Campaign Cost per Email ($)", 0.02, 0.50, 0.15, 0.01)
        margin_rate = col_s2.slider("Gross Margin (%)", 10, 80, 40, 5) / 100.0

        roi_uplift = simulate_campaign_roi(
            eval_df["visit"],
            eval_df["conversion"],
            eval_df["spend"],
            eval_df[f"score_{best_model_name}"],
            eval_df["treatment"],
            cost_per_email=cost_per_email,
            margin_rate=margin_rate,
        )
        roi_resp = simulate_campaign_roi(
            eval_df["visit"],
            eval_df["conversion"],
            eval_df["spend"],
            eval_df["score_ResponseBaseline"],
            eval_df["treatment"],
            cost_per_email=cost_per_email,
            margin_rate=margin_rate,
        )

        opt_idx = int(roi_uplift["net_incremental_profit"].idxmax())
        opt_pct_default = int(round(roi_uplift.loc[opt_idx, "target_pct"]))
        chosen_pct = col_s3.slider("Selected Target Cutoff (%)", 5, 100, opt_pct_default, 5)

        chosen_row = roi_uplift.iloc[(roi_uplift["target_pct"] - chosen_pct).abs().argsort()[:1]].iloc[0]
        blast_row = roi_uplift.iloc[-1]
        resp_same_row = roi_resp.iloc[(roi_resp["target_pct"] - chosen_pct).abs().argsort()[:1]].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Net Profit @ Selected Cutoff",
            f"${chosen_row['net_incremental_profit']:,.2f}",
            f"ROI: {chosen_row['roi_pct']:.1f}%",
        )
        k2.metric(
            "Net Profit @ Blast-All (100%)",
            f"${blast_row['net_incremental_profit']:,.2f}",
            f"ROI: {blast_row['roi_pct']:.1f}%",
        )
        k3.metric(
            "Profit Gain vs Blast-All",
            f"${chosen_row['net_incremental_profit'] - blast_row['net_incremental_profit']:+,.2f}",
            f"Budget saved: {100 - chosen_row['target_pct']:.0f}%",
        )
        k4.metric(
            "Profit Gain vs Response ML",
            f"${chosen_row['net_incremental_profit'] - resp_same_row['net_incremental_profit']:+,.2f}",
            f"At top {chosen_row['target_pct']:.0f}%",
        )

        fig_roi = go.Figure()
        fig_roi.add_trace(
            go.Scatter(
                x=roi_uplift["target_pct"],
                y=roi_uplift["net_incremental_profit"],
                mode="lines+markers",
                name=f"Best Uplift ({best_model_name})",
                line=dict(width=3, color="#1f77b4"),
            )
        )
        fig_roi.add_trace(
            go.Scatter(
                x=roi_resp["target_pct"],
                y=roi_resp["net_incremental_profit"],
                mode="lines+markers",
                name="Traditional Response ML (Baseline)",
                line=dict(width=2, dash="dash", color="#ff7f0e"),
            )
        )
        fig_roi.add_trace(
            go.Scatter(
                x=[5, 100],
                y=[
                    blast_row["incremental_gross_profit"] * 0.05 - blast_row["campaign_cost"] * 0.05,
                    blast_row["net_incremental_profit"],
                ],
                mode="lines",
                name="Random Targeting",
                line=dict(dash="dot", color="gray"),
            )
        )
        fig_roi.add_vline(x=chosen_row["target_pct"], line_dash="dash", line_color="#2ca02c")
        fig_roi.update_layout(
            title="Net Incremental Profit Curve Across Target Population Cutoffs",
            xaxis_title="Customers Targeted (%)",
            yaxis_title="Net Incremental Profit ($ on Held-Out Test Set)",
            height=430,
            hovermode="x unified",
        )
        st.plotly_chart(fig_roi, width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: SHAP Uplift Drivers & 4-Quadrant Personas
    # ------------------------------------------------------------------
    with tab4:
        c_left, c_right = st.columns([1.05, 1.0])
        with c_left:
            st.subheader(f"Global SHAP Drivers of CATE ({best_model_name})")
            shap_top = shap_global_df.head(10).sort_values("mean_abs_shap", ascending=True)
            fig_shap = px.bar(
                shap_top,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={"Positive (+)": "#2ca02c", "Negative (-)": "#d62728"},
                labels={
                    "mean_abs_shap": "Mean |SHAP Value| on Predicted CATE",
                    "feature": "Feature",
                    "direction": "Effect on Uplift",
                },
            )
            fig_shap.update_layout(height=400, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_shap, width="stretch")

        with c_right:
            st.subheader("4-Quadrant Persona Summary")
            quad_disp = quad_df.copy()
            for col in ["mean_pred_cate", "mean_baseline_prob", "observed_treat_rate", "observed_ctrl_rate", "observed_uplift"]:
                quad_disp[col] = quad_disp[col] * 100.0
            st.dataframe(
                quad_disp.style.format(
                    {
                        "users": "{:,}",
                        "share_pct": "{:.1f}%",
                        "mean_pred_cate": "{:+.2f} pp",
                        "mean_baseline_prob": "{:.2f}%",
                        "observed_treat_rate": "{:.2f}%",
                        "observed_ctrl_rate": "{:.2f}%",
                        "observed_uplift": "{:+.2f} pp",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

            sample_scatter = eval_df.sample(n=min(1500, len(eval_df)), random_state=42)
            fig_quad = px.scatter(
                sample_scatter,
                x="baseline_prob",
                y=f"score_{best_model_name}",
                color="quadrant",
                opacity=0.65,
                labels={
                    "baseline_prob": "Baseline Propensity E[Y | X, T=0]",
                    f"score_{best_model_name}": "Predicted CATE Uplift",
                    "quadrant": "Persona",
                },
                title="Customer Uplift Map (Sampled Test Users)",
            )
            fig_quad.add_hline(y=0.0, line_dash="dot", line_color="gray")
            fig_quad.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_quad, width="stretch")

        st.divider()
        st.subheader("Interactive Customer What-If Simulator (Live Inference)")
        w1, w2, w3, w4 = st.columns(4)
        recency_in = w1.slider("Recency (months since last purchase)", 1, 12, 4)
        history_in = w2.number_input("Historical Spend ($)", min_value=10.0, max_value=3000.0, value=220.0, step=10.0)
        zip_in = w3.selectbox("Zip Code", options=ZIP_CATEGORIES, index=1)
        channel_in = w4.selectbox("Channel", options=CHANNEL_CATEGORIES, index=2)

        w5, w6, w7, _ = st.columns(4)
        mens_in = int(w5.checkbox("Bought Mens Merchandise", value=True))
        womens_in = int(w6.checkbox("Bought Womens Merchandise", value=False))
        newbie_in = int(w7.checkbox("New Customer (Newbie)", value=False))

        sim_row = pd.DataFrame(
            [
                {
                    "recency": recency_in,
                    "history": history_in,
                    "mens": mens_in,
                    "womens": womens_in,
                    "zip_code": zip_in,
                    "newbie": newbie_in,
                    "channel": channel_in,
                }
            ]
        )
        X_sim, _ = build_feature_matrix(sim_row)
        pred_cate = float(models_bundle["best_visit_model"].predict_cate(X_sim)[0])
        pred_base = float(models_bundle["t_learner_visit"].predict_baseline(X_sim)[0])
        pred_quad = _classify_single_customer(
            pred_cate,
            pred_base,
            models_bundle["cate_high_threshold_visit"],
            models_bundle["baseline_high_threshold_visit"],
        )
        arm_rec_df = models_bundle["multi_recommender"].predict_arm_cates(X_sim).iloc[0]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Visit Uplift (CATE)", f"{pred_cate * 100:+.2f} pp")
        r2.metric("Baseline Visit Prob (No Email)", f"{pred_base * 100:.2f}%")
        r3.metric("Assigned Persona", pred_quad)
        r4.metric(
            "Recommended Email Arm",
            str(arm_rec_df["recommended_arm"]).replace("_", " ").title(),
            f"Mens {arm_rec_df['cate_mens']*100:+.2f}pp | Womens {arm_rec_df['cate_womens']*100:+.2f}pp",
        )

    # ------------------------------------------------------------------
    # TAB 5: Multi-Treatment Policy (Mens vs Womens vs No E-Mail)
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("Off-Policy Evaluation via Inverse Propensity Weighting (IPW)")
        ipw_visit = summary["ipw_policy_evaluation"]["visit"]
        ipw_spend = summary["ipw_policy_evaluation"]["spend"]

        ipw_col1, ipw_col2 = st.columns(2)
        with ipw_col1:
            v_rows = []
            for pol, vals in ipw_visit.items():
                v_rows.append(
                    {
                        "policy": pol,
                        "visit_rate_pct": vals["policy_value"] * 100.0,
                        "err_plus": (vals["ci_high"] - vals["policy_value"]) * 100.0,
                        "err_minus": (vals["policy_value"] - vals["ci_low"]) * 100.0,
                    }
                )
            v_df = pd.DataFrame(v_rows)
            fig_ipw_v = px.bar(
                v_df,
                x="policy",
                y="visit_rate_pct",
                error_y="err_plus",
                error_y_minus="err_minus",
                color="policy",
                title="Expected Visit Rate (%) with 95% Bootstrap CI",
                labels={"policy": "Targeting Policy", "visit_rate_pct": "IPW Visit Rate (%)"},
            )
            fig_ipw_v.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_ipw_v, width="stretch")

        with ipw_col2:
            s_rows = []
            for pol, vals in ipw_spend.items():
                s_rows.append(
                    {
                        "policy": pol,
                        "expected_spend": vals["policy_value"],
                        "err_plus": vals["ci_high"] - vals["policy_value"],
                        "err_minus": vals["policy_value"] - vals["ci_low"],
                    }
                )
            s_df = pd.DataFrame(s_rows)
            fig_ipw_s = px.bar(
                s_df,
                x="policy",
                y="expected_spend",
                error_y="err_plus",
                error_y_minus="err_minus",
                color="policy",
                title="Expected Spend ($/user) with 95% Bootstrap CI",
                labels={"policy": "Targeting Policy", "expected_spend": "IPW Expected Spend ($)"},
            )
            fig_ipw_s.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig_ipw_s, width="stretch")

        visit_eval_df = load_parquet("test_eval_visit.parquet")
        st.subheader("Recommended Treatment Arm Distribution by Historical Merch Segment")
        visit_eval_df["merch_profile"] = np.select(
            [
                (visit_eval_df["mens"] == 1) & (visit_eval_df["womens"] == 1),
                visit_eval_df["mens"] == 1,
                visit_eval_df["womens"] == 1,
            ],
            ["Both Mens & Womens", "Mens Only", "Womens Only"],
            default="Neither",
        )
        ct = (
            pd.crosstab(
                visit_eval_df["merch_profile"],
                visit_eval_df["recommended_arm"],
                normalize="index",
            )
            * 100.0
        )
        fig_hm = px.imshow(
            ct.round(1),
            text_auto=True,
            color_continuous_scale="Blues",
            labels=dict(x="Recommended Arm", y="Customer Purchase History", color="Share (%)"),
            title="Personalized Arm Allocation (%) Across Customer Segments",
        )
        fig_hm.update_layout(height=340)
        st.plotly_chart(fig_hm, width="stretch")


if __name__ == "__main__":
    main()

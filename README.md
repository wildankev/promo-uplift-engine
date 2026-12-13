# Promo Optimization Engine: Causal Inference & Uplift Modeling

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live_Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://promo-uplift-engine-hbb2kjti9py7frrwjgam6k.streamlit.app/)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-blue?logo=github)](https://github.com/wildankev/promo-uplift-engine/releases)
[![Tests](https://img.shields.io/badge/Pytest-8%2F8_Passing-2EA44F?logo=pytest&logoColor=white)](./tests)

An end-to-end **Product Data Science** project built on the **Kevin Hillstrom MineThatData E-Mail Analytics** randomized controlled trial (`n = 64,000`). Instead of predicting *who is likely to buy* (traditional propensity ML), this engine estimates each customer's **Conditional Average Treatment Effect (CATE)**—measuring the incremental lift *caused* by sending a promotional email—and optimizes **who to target** and **which campaign arm to send** (`Mens E-Mail`, `Womens E-Mail`, or `No E-Mail`).

---

## Live Interactive Demo

**[Launch Live Dashboard on Streamlit Cloud](https://promo-uplift-engine-hbb2kjti9py7frrwjgam6k.streamlit.app/)**

Explore all five interactive modules directly in the browser (powered by pre-computed artifacts & live model inference):
1. **A/B Sanity & CUPED:** SRM Chi-Square check, Love plot covariate balance (`|SMD| < 0.10`), 3-arm breakdown, and CUPED variance reduction.
2. **Uplift Benchmark & Qini:** Held-out Qini curves, AUUC, Uplift@K, and decile calibration comparing 5 causal estimators against `ResponseBaseline`.
3. **Campaign ROI Simulator:** Adjust email cost, gross margin, and target cutoff % in real time to compare net profit vs. blast-all and propensity targeting.
4. **SHAP & 4-Quadrant Personas:** Inspect global CATE drivers, persona segmentation (*Persuadables*, *Sure Things*, *Lost Causes*, *Sleeping Dogs*), and run **live What-If customer inference**.
5. **Multi-Treatment Policy:** Inverse Propensity Weighting (IPW) off-policy evaluation (`Mens E-Mail` vs. `Womens E-Mail` vs. `No E-Mail`) with 95% bootstrap CIs.

---

## Business Problem & Why Traditional ML Fails

When marketing teams blast promotions to everyone—or use standard supervised models predicting $P(Y=1 \mid X)$—they systematically overspend on **Sure Things** (customers who would buy anyway) and risk irritating **Sleeping Dogs** (customers with negative treatment effect).

Uplift modeling partitions customers into four actionable quadrants:

| Quadrant | Baseline Propensity | Causal Uplift (CATE) | Action |
| :--- | :--- | :--- | :--- |
| **Persuadables** | Moderate / Low | High Positive | **Target** — promo changes their decision |
| **Sure Things** | High | Near Zero | **Do Not Target** — save margin/budget |
| **Lost Causes** | Low | Near Zero | **Do Not Target** — low incremental ROI |
| **Sleeping Dogs** | Any | Negative | **Suppress** — promo reduces engagement |

---

## System Architecture

```mermaid
flowchart LR
    A["Hillstrom RCT CSV<br/>(64,000 users, 3 arms)"] --> B["Leakage-Free Feature Pipeline<br/>(src/data.py)"]
    B --> C["Experimental Rigor<br/>SRM, SMD Balance, ATE & CUPED<br/>(src/ab_checks.py)"]
    B --> D["Causal Estimators<br/>S / T / X / DR-Learner & CausalForestDML<br/>(src/models.py)"]
    D --> E["Uplift & Policy Evaluation<br/>Qini AUC, Deciles, ROI, IPW<br/>(src/metrics.py)"]
    D --> F["SHAP CATE Drivers<br/>4-Quadrant Personas<br/>(src/explain.py)"]
    E --> G["Streamlit ROI Simulator &<br/>What-If Inference App"]
    F --> G
```

---

## Verified Experimental & Modeling Results

All metrics below are generated reproducibly by `python -m src.train` on a stratified 70/30 split (`44,800` train / `19,200` held-out test).

### 1. Experimental Validity & CUPED Variance Reduction
* **Sample Ratio Mismatch (SRM):** Passed ($\chi^2 = 0.2025$, $p = 0.9037$ across 3 arms: `21,306` No E-Mail, `21,307` Mens E-Mail, `21,387` Womens E-Mail).
* **Covariate Balance:** All 14 pre-treatment features balanced ($\max |\text{SMD}| = 0.0116 < 0.10$).
* **Average Treatment Effect (Any Email vs Control):**
  * **Visit Rate:** `+6.09 pp` (`16.70%` vs `10.62%`, `+57.35%` relative lift, $p = 5.09 \times 10^{-106}$), **CUPED variance reduction: `2.72%`**
  * **Conversion Rate:** `+0.50 pp` (`1.07%` vs `0.57%`, `+86.53%` relative lift, $p = 5.04 \times 10^{-12}$)
  * **Average Spend:** `+$0.60/user` (`$1.25` vs `$0.65`, `+91.42%` relative lift, $p = 1.15 \times 10^{-7}$)

### 2. Uplift Benchmark on Held-Out Test Set (`n = 19,200`)

| Outcome | Model | Causal? | Qini Area | Qini Coeff | AUUC | Uplift@20% | Uplift@30% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Visit** | **SLearner** | Yes | **48.51** | **0.0302** | **437.74** | **+9.18 pp** | **+8.06 pp** |
| Visit | ResponseBaseline | No | 44.17 | 0.0275 | 433.40 | +8.67 pp | +7.54 pp |
| Visit | TLearner | Yes | 13.97 | 0.0087 | 403.20 | +7.15 pp | +7.62 pp |
| Visit | CausalForestDML | Yes | 13.02 | 0.0081 | 402.24 | +6.13 pp | +5.61 pp |
| Visit | XLearner | Yes | 10.61 | 0.0066 | 399.83 | +7.70 pp | +7.07 pp |
| Visit | DRLearner | Yes | 5.30 | 0.0033 | 394.53 | +7.21 pp | +6.46 pp |
| **Conversion** | **SLearner** | Yes | **10.66** | **0.1015** | **42.09** | **+0.95 pp** | **+0.85 pp** |
| Conversion | ResponseBaseline | No | 8.50 | 0.0810 | 39.93 | +0.84 pp | +0.90 pp |
| Conversion | XLearner | Yes | 8.29 | 0.0790 | 39.72 | +0.90 pp | +0.72 pp |
| Conversion | CausalForestDML | Yes | 7.31 | 0.0696 | 38.74 | +0.67 pp | +0.89 pp |

### 3. Business ROI & Multi-Treatment Policy Highlights
* **Selective Targeting ROI (`conversion` ranking @ `$0.15`/email, `40%` margin):** Targeting the top **80%** yields **`$1,887.80`** net incremental profit (**`81.9%` ROI**) on the held-out test set vs **`$855.40`** for blast-all (`100%`), saving **20%** of campaign spend while more than doubling net profit.
* **Multi-Treatment Off-Policy Evaluation (IPW on `visit`):**
  * **Personalized Policy (`Mens` / `Womens` / `Control`):** **`18.34%`** (`95% CI [17.48%, 19.14%]`)
  * **Always Mens E-Mail:** `18.27%` (`[17.38%, 19.09%]`)
  * **Always Womens E-Mail:** `15.13%` (`[14.23%, 16.06%]`)
  * **Always No E-Mail:** `10.62%` (`[9.87%, 11.44%]`)
  * Allocation split: `73.3%` Mens E-Mail, `25.5%` Womens E-Mail, `1.2%` No E-Mail.

### 4. Error Analysis & Methodological Nuance
* **Why `SLearner` outperformed `T/X/DR-Learner` & `CausalForestDML`:** In Hillstrom, treatment heterogeneity is modest relative to strong shared baseline predictors (`recency`, `history`, prior `mens`/`womens` affinity). `SLearner` pools all 44,800 training rows into one regularized tree ensemble (`max_depth=4`, `min_child_samples=100`), sharing statistical strength instead of splitting data or regressing high-variance inverse-propensity pseudo-outcomes.
* **Sparsity of `conversion` (`0.90%`) vs `visit` (`14.68%`):** `visit` provides ~16x denser signal for training CATE and multi-treatment policies; `conversion` and `spend` (`>99%` zeros) have wide confidence intervals, making `visit`-trained policies combined with margin-aware ROI simulation a safer production proxy.

---

## Project Structure

```text
promo-uplift-engine/
├── app/
│   └── streamlit_app.py        # 5-tab interactive dashboard & What-If simulator
├── artifacts/                  # Generated metrics, parquet tables & serialized models
├── data/raw/                   # Auto-downloaded Hillstrom CSV
├── src/
│   ├── config.py               # Paths, URLs, constants
│   ├── data.py                 # Download, validation, leakage-free feature engineering
│   ├── ab_checks.py            # SRM, SMD balance, ATE, CUPED
│   ├── metrics.py              # Qini curve/AUUC, Uplift@K, Deciles, ROI, IPW
│   ├── models.py               # ResponseBaseline, S/T/X/DR-Learner, CausalForestDML, MultiTreatment
│   ├── explain.py              # SHAP CATE driver attribution
│   └── train.py                # End-to-end training & artifact export
├── tests/
│   ├── test_ab_checks.py
│   ├── test_metrics.py
│   └── test_models.py
└── requirements.txt
```

---

## Quickstart

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run unit tests
python -m pytest -v

# 3. Train models, run A/B & IPW checks, and generate artifacts
python -m src.train

# 4. Launch the interactive Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Releases

### `v1.0.0` — Initial Public Release
* Full causal & uplift pipeline (`src/`) covering experimental sanity checks (SRM, SMD, ATE, CUPED), 6 benchmarked estimators (`ResponseBaseline`, `SLearner`, `TLearner`, `XLearner`, `DRLearner`, `CausalForestDML`), SHAP CATE attribution, and pairwise `MultiTreatmentRecommender` with Hajek IPW evaluation.
* Reproducible `8/8` `pytest` suite (`tests/`).
* Deployed interactive 5-tab Streamlit Cloud dashboard with live What-If inference: [Launch App](https://promo-uplift-engine-hbb2kjti9py7frrwjgam6k.streamlit.app/).

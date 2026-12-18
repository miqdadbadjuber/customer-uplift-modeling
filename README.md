<div align="center">

![Project Banner](assets/banner.png)

# Customer Uplift Modeling & Budget Optimization

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=flat-square&logo=lightgbm&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

</div>

Predicting raw conversion probability P(Y | X) wastes promotional spend on customers who would buy at full price anyway. This project estimates Individual Treatment Effect (ITE / uplift) across a simulated 30,000-customer A/B promotional dataset (`dataset/customer_uplift_data.csv`) and locks a profit-maximizing voucher threshold on validation data before testing on the holdout cohort.

## Cohort Balance & Raw Conversion Lift

Across 30,000 simulated user interactions (50.37% treated, 49.63% control), pre-treatment covariates (`recency_days`, `history_spend`, `visit_frequency`, `browse_duration_mins`, `discount_sensitivity_score`) stay balanced across arms while overall conversion climbs from 10.26% (control) to 25.63% (treated).

| Membership Tier | Control Conversion | Treated Conversion | Raw Lift |
| :--- | :---: | :---: | :---: |
| Standard | 8.69% | 23.02% | +14.34 pp |
| Silver | 9.86% | 27.42% | +17.57 pp |
| Gold | 12.32% | 27.49% | +15.17 pp |
| Platinum | 16.75% | 30.09% | +13.35 pp |

## Meta-Learner Benchmarking (T-Learner vs S-Learner)

Records are split 60 / 15 / 25 (18,000 train / 4,500 validation / 7,500 test) stratified jointly on treatment and conversion. A scikit-learn `ColumnTransformer` standardizes the 5 numeric features and one-hot encodes `preferred_device`, `membership_tier`, and `channel_source` without touching the treatment indicator.

- **T-Learner** fits two independent LightGBM classifiers on control (T = 0) and treated (T = 1) users.
- **S-Learner** fits one joint LightGBM classifier with treatment appended as an input feature.

| Meta-Learner | Val AUUC Gain (n = 4,500) | Test AUUC Gain (n = 7,500) | Selection |
| :--- | :---: | :---: | :--- |
| T-Learner (Dual LightGBM) | 16.72 | 34.28 | Selected on validation Qini |
| S-Learner (Single LightGBM) | 9.86 | 38.47 | Reference benchmark |

AUUC Gain measures unnormalized cumulative incremental conversions above the random diagonal, so absolute totals scale with evaluation split size.

<p align="center">
  <img src="assets/qini-curve-benchmark.png" alt="Qini curve comparing T-Learner, S-Learner, and random baseline" width="720">
</p>

## Validation-Locked Promotional Budget Frontier

Assume a $40.00 gross margin per incremental purchase and a $7.00 incentive cost per targeted user (break-even uplift = 7 / 40 = 17.5%). Instead of fitting the cutoff on test outcomes, we locate the profit-maximizing threshold tau >= 0.2333 on validation (targeting ~14.2% of validation customers) and freeze it for the 7,500-user holdout evaluation:

| Targeting Strategy | Targeted Test Users | Holdout Net Profit | Difference vs Blast-All |
| :--- | :---: | :---: | :--- |
| Blast-All (100% targeted) | 7,500 (100.0%) | -$6,423.83 | Baseline loss |
| Validation-locked policy (tau >= 0.2333) | 1,146 (15.3%) | +$1,535.55 | +$7,959.38 net gain |

<p align="center">
  <img src="assets/incremental-roi-frontier.png" alt="Net incremental profit curve on holdout test set" width="720">
</p>

## Customer Archetypes & CATE Heterogeneity Drivers

Plotting baseline conversion propensity against predicted uplift separates four campaign segments: **Persuadables** (low baseline, high positive lift), **Sure Things** (high baseline >= 0.20, low lift), **Lost Causes** (low baseline, low lift), and **Sleeping Dogs** (negative uplift, where discounts lower conversion). Inside `score_customer_uplift`, negative uplift is evaluated first so high-baseline Sleeping Dogs are never routed as Sure Things.

<p align="center">
  <img src="assets/uplift-segmentation-matrix.png" alt="Customer archetype quadrants from baseline propensity and estimated uplift" width="740">
</p>

<p align="center">
  <img src="assets/uplift-distribution-by-tier.png" alt="Predicted uplift across membership tiers and devices" width="760">
</p>

On holdout customers, Silver tier exhibits the highest average predicted lift (mean 0.1755, std 0.0767), whereas Platinum shows the widest spread (mean 0.1303, std 0.0980). Fitting a surrogate LightGBM regressor directly to predicted uplift identifies which behavioral features drive treatment heterogeneity rather than raw conversion frequency: `recency_days` (370 splits), `browse_duration_mins` (324), `history_spend` (309), and `discount_sensitivity_score` (219).

<p align="center">
  <img src="assets/feature-causal-importance.png" alt="CATE surrogate feature split counts on estimated uplift" width="700">
</p>

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook customer_uplift_modeling.ipynb
```

Running [customer_uplift_modeling.ipynb](customer_uplift_modeling.ipynb) regenerates all five plots in `assets/` and exports `models/t_learner_uplift_pipeline.joblib`.

LICENSE: [MIT](LICENSE)

# Prescriptive Churn Decision Support Framework

Python implementation of the framework described in the thesis methodology (Chapter 3): churn prediction at an account-level snapshot, account value and action eligibility, budget-constrained selection of retention actions (exact and greedy), and evaluation by Monte Carlo simulation against prediction-only targeting.

## Dataset

RavenStack SaaS Subscription and Churn Analytics Dataset (rivalytics, MIT licence):
https://www.kaggle.com/datasets/rivalytics/saas-subscription-and-churn-analytics-dataset

Download the five CSV files and place them in `data/raw/`:

| File | Rows | Used for |
|---|---|---|
| `ravenstack_accounts.csv` | 500 | account attributes, churn flag |
| `ravenstack_subscriptions.csv` | 5,000 | recurring revenue, seats, billing, history |
| `ravenstack_feature_usage.csv` | 25,000 | usage features |
| `ravenstack_support_tickets.csv` | 2,000 | support features |
| `ravenstack_churn_events.csv` | 600 | churn date and reactivation logic |

With the Kaggle command line client: `kaggle datasets download -d rivalytics/saas-subscription-and-churn-analytics-dataset -p data/raw --unzip`.

The loader matches column names case-insensitively, accepts a few alternative names and stops with a message that lists the missing columns if a file does not match.

## Installation

Python 3.10 or later (on Windows: `winget install Python.Python.3.12`).

```
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Alternatively with `uv`: `uv sync`, then prefix the commands below with `uv run`.

## Running

```
python -m churnfw all
```

Single stages can be run in order: `prepare`, `predict`, `decide`, `simulate`, `sensitivity`, `report`. All settings are in `config.yaml`. With the default configuration (5 x 10 cross-validation, 500 trees, 1,000 replications) a full run takes a few minutes.

Options:

| Option | Purpose |
|---|---|
| `--config PATH` | use another configuration file |
| `--snapshot YYYY-MM-DD` | alternative snapshot date (robustness check) |
| `--churn-definition flag_or_all_subscriptions_ended` | alternative account-level churn definition |
| `--output-tag NAME` | write results to `outputs/NAME/` so that variants do not overwrite each other |

Example of a robustness run:

```
python -m churnfw all --snapshot 2024-03-31 --output-tag snapshot_march
```

## Pipeline and thesis mapping

| Stage | Module | Thesis section | Equations |
|---|---|---|---|
| Load and audit the five tables | `loader.py` | 3.4, 4.3 | |
| Account-level churn and reconciliation | `churn_definition.py` | 3.4, 4.3 | |
| Snapshot population, label, features | `features.py` | 3.5, 3.6 | (3.1) |
| Models, repeated cross-validation, calibration, out-of-fold probabilities | `modelling.py` | 3.7 | (3.2) to (3.4) |
| Value, eligibility, cost, benefit, net benefit, budget | `decision.py` | 3.8.1, 3.8.2 | (3.5) to (3.10) |
| Exact selection, greedy selection, baselines | `optimise.py` | 3.8.2, 3.9 | (3.11) to (3.14) |
| Monte Carlo simulation, optimality gap, probability of outperformance | `simulate.py` | 3.9 | (3.15) to (3.17) |
| Stability, one-at-a-time sensitivity | `sensitivity.py` | 3.9 | (3.18) |
| Tables and figures | `reporting.py`, `pipeline.py` | Chapter 4 | |

Table 3.2 corresponds to the `economics`, `actions` and `sensitivity` blocks of `config.yaml`.

## Method as implemented

**Churn definition.** An account is churned when its churn flag is set and it has a dated churn event that is not a reactivation; the churn date is the latest such event. Flagged accounts without a dated event are reported and excluded. The reconciliation of flag, events and cancelled subscriptions is written to `churn_reconciliation.csv`.

**Snapshot and label.** Snapshot date S (default 2024-06-30). Population: accounts signed up on or before S, not churned on or before S, with an active subscription at S. Label y = 1 when the churn date lies in (S, S + 6 months]. The population steps are written to `population_waterfall.csv`.

**Leakage control.** Features use only records dated on or before S. The churn flag, the churn events table and subscription end dates after S are never features. Ticket resolution time and satisfaction are used only for tickets closed on or before S, and first response time only when the response happened on or before S. Scaling, imputation, encoding and calibration are fitted inside the training folds.

**Features.** General: industry, country, referral source, tenure. Subscription: recurring revenue, seats, number of subscriptions, plan tier, billing period, auto-renewal share, trial share, upgrade and downgrade history, recent downgrade, days to renewal derived from start date and billing frequency. Usage: activity over 30 and 90 days, trend, distinct features, error rate, beta use. Support: ticket count, high-priority share, resolution time, first response time, satisfaction with a missing indicator, escalations.

**Prediction.** Logistic Regression and Random Forest on five feature configurations: (i) general; (ii) general and subscription; (iii) general and usage; (iv) general and support; (v) general and all SaaS-specific. Repeated stratified 5-fold cross-validation with 10 repeats; the same splits for every model and configuration. Class weights are used and the probabilities are calibrated inside each training fold (sigmoid). Metrics: PR-AUC, ROC-AUC, Recall@20%, Brier score. The out-of-fold probability of an account is its average over the repeats. The selected model is the one with the highest mean PR-AUC in the selected configuration (configuration v by default). A gradient boosting check can be switched on with `prediction.gradient_boosting_check`.

**Decision stage.** Account value V = MRR x margin x horizon. The five actions, their staff-hour or discount costs and their low, base and high effects come from Table 3.2. Eligibility rules use percentiles of the snapshot population (`eligibility` block); `eligibility_coverage.csv` reports how many accounts each rule covers, and every recommendation lists the conditions that made the action eligible. Expected benefit B = p x e x V and net benefit N = B - cost. The budget at level alpha is alpha times the cost of treating every eligible account with its best action.

**Selection.** The exact method is a multiple-choice knapsack solved as a mixed-integer programme with `scipy.optimize.milp`; the greedy method ranks pairs by net benefit per unit of cost. Only pairs with positive net benefit are candidates, and each account receives at most one action.

**Strategies compared at the same budget.** Framework with exact selection, framework with greedy selection, prediction-only targeting (highest probability), and ranking by probability multiplied by account value. The two baselines give one pre-specified standard action (`simulation.standard_action`, default customer-success outreach) and ignore eligibility rules.

**Simulation.** 1,000 replications. Each action's effect is drawn once per replication from a triangular distribution (low, base, high), and the same draws are used for all strategies and budget levels. Selections are made with the base-case effects and evaluated under the drawn effects. Reported: mean, standard deviation and 5th and 95th percentiles of net benefit, probability that net benefit is negative, spend, budget utilisation, contribution value protected, optimality gap, and the probability of outperformance with its standard error.

**Sensitivity.** Stability of the selected pairs across budget levels and effect scenarios (Jaccard overlap); one-at-a-time variation of margin, hourly cost, value horizon, discount and a scale applied to the true effects (decisions keep using the base effects); break-even effect per eligible pair.

## Outputs

Written to `outputs/` (or the tagged sub-folder):

- `tables/`: all result tables as CSV. The column `result_type` marks each table as `observed` (from the data), `assumed` (depends on the assumed effects, costs and margin) or `simulated`.
- `figures/`: PNG figures for the predictive results, calibration, feature importance, action mix, net benefit by strategy and budget, simulated distributions, probability of outperformance, stability heat map and sensitivity charts.
- `run_metadata.json` and `selected_model.json`.
- `work/`: intermediate files exchanged between stages.

Key tables: `churn_reconciliation`, `population_waterfall`, `class_balance`, `cv_summary`, `cv_paired_differences`, `calibration_curve`, `eligibility_coverage`, `optimisation_results`, `recommendations`, `simulation_summary`, `probability_of_outperformance`, `stability_summary`, `sensitivity_one_at_a_time`, `break_even_effects`.

## Interpretation notes

- Predictive results are observed. Net benefit, recommendations and outperformance depend on the assumed intervention effects, costs and margin in Table 3.2; the dataset contains no retention interventions, so these results are conditional on the assumptions and are not evidence of real-world retention improvement.
- Before reporting, check `population_waterfall.csv` and `class_balance.csv`. If the label window contains very few churners, choose an earlier snapshot date; if too many accounts are lost at the active-subscription step, set `snapshot.require_active_subscription` to `false` and report this.
- The dataset is synthetic. The snapshot must leave a full six-month window inside the data, which ends on 31 December 2024.

## Tests

```
pip install -e ".[test]"
pytest
```

The tests cover schema errors, the churn definition, the label window, absence of look-ahead in the features, the worked numerical example, equality of the exact method with brute-force enumeration, the simulation, and a full run on generated data in the RavenStack format (`tests/synthetic.py`).

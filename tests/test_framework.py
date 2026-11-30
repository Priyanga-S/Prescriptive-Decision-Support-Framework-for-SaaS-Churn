from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from churnfw.churn_definition import account_churn
from churnfw.config import Economics
from churnfw.decision import account_value, action_cost, full_coverage_cost
from churnfw.features import build_snapshot
from churnfw.loader import load_tables
from churnfw.modelling import recall_at_fraction
from churnfw.optimise import exact_selection, greedy_selection, selection_checks
from churnfw.pipeline import run
from churnfw.simulate import draw_effects, summarise_draws
from churnfw.sensitivity import jaccard


def test_missing_column_is_reported(cfg, tmp_path):
    broken = tmp_path / "raw"
    broken.mkdir()
    for name, filename in cfg.files.items():
        frame = pd.read_csv(cfg.raw_dir / filename)
        if name == "accounts":
            frame = frame.drop(columns=["industry"])
        frame.to_csv(broken / filename, index=False)
    cfg.raw_dir = broken
    with pytest.raises(ValueError, match="industry"):
        load_tables(cfg)


def test_churn_definition_statuses(cfg):
    tables = load_tables(cfg)
    churn = account_churn(tables, "flag_and_event")
    flagged_with_event = churn["status"] == "flag_with_event"
    assert churn.loc[flagged_with_event, "churned"].all()
    assert churn.loc[flagged_with_event, "churn_date"].notna().all()
    undated = churn["status"] == "flag_without_event"
    assert not churn.loc[undated, "usable"].any()
    assert not churn.loc[churn["status"] == "event_without_flag", "churned"].any()


def test_label_window_and_population(cfg):
    tables = load_tables(cfg)
    churn = account_churn(tables, cfg.churn_definition)
    snap = build_snapshot(tables, churn, cfg)
    population = snap.population.merge(churn[["account_id", "churn_date"]], on="account_id", suffixes=("", "_c"))
    positives = population[population["y"] == 1]
    assert (positives["churn_date_c"] > cfg.snapshot_date).all()
    assert (positives["churn_date_c"] <= cfg.window_end).all()
    assert not ((population["churn_date_c"] <= cfg.snapshot_date) & population["churn_date_c"].notna()).any()
    assert population["account_id"].is_unique
    assert population["y"].sum() > 10


def test_features_ignore_records_after_snapshot(cfg):
    tables = load_tables(cfg)
    churn = account_churn(tables, cfg.churn_definition)
    reference = build_snapshot(tables, churn, cfg).population

    after = cfg.snapshot_date
    tables.feature_usage = tables.feature_usage.copy()
    future_usage = tables.feature_usage["usage_date"] > after
    tables.feature_usage.loc[future_usage, "usage_count"] = 10**6
    future_tickets = tables.support_tickets["submitted_at"] > after
    tables.support_tickets = tables.support_tickets[~future_tickets]
    tables.subscriptions = tables.subscriptions[tables.subscriptions["start_date"] <= after]
    shifted = build_snapshot(tables, churn, cfg).population

    feature_columns = [c for c in reference.columns if c not in ("y",)]
    pd.testing.assert_frame_equal(reference[feature_columns], shifted[feature_columns])


def test_value_and_costs_match_worked_example():
    econ = Economics(0.70, 12, 60.0, 0.10, 6)
    mrr = np.array([5000.0])
    value = account_value(mrr, econ)
    assert value[0] == pytest.approx(42000.0)

    from churnfw.config import load_config
    from pathlib import Path

    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")
    p = 0.30
    expected = {"outreach": 768.0, "onboarding": 660.0, "escalation": 900.0, "plan_adjustment": -480.0, "adoption": 828.0}
    for key, spec in cfg.actions.items():
        cost = action_cost(spec, mrr, econ)[0]
        net = p * spec.effect("base") * value[0] - cost
        assert net == pytest.approx(expected[key])


def _random_pairs(rng, accounts=12):
    rows = []
    for a in range(accounts):
        for action in ("outreach", "onboarding", "adoption"):
            cost = float(rng.integers(50, 400))
            net = float(rng.normal(150, 200))
            rows.append(
                {"row": a, "account_id": f"A{a}", "action": action, "p": 0.3, "value": 1000.0, "cost": cost,
                 "effect": 0.1, "benefit": net + cost, "net": net}
            )
    return pd.DataFrame(rows)


def test_exact_matches_brute_force_and_beats_greedy():
    rng = np.random.default_rng(5)
    for _ in range(5):
        pairs = _random_pairs(rng, accounts=7)
        budget = float(pairs["cost"].sum() * 0.25)
        exact = exact_selection(pairs, budget)
        greedy = greedy_selection(pairs, budget)
        selection_checks(exact, budget)
        selection_checks(greedy, budget)

        positive = pairs[pairs["net"] > 0]
        groups = [g.index.tolist() + [None] for _, g in positive.groupby("account_id")]
        best = 0.0
        for combo in itertools.product(*groups):
            chosen = [i for i in combo if i is not None]
            if positive.loc[chosen, "cost"].sum() <= budget:
                best = max(best, positive.loc[chosen, "net"].sum())
        assert exact["net"].sum() == pytest.approx(best)
        assert exact["net"].sum() >= greedy["net"].sum() - 1e-9


def test_recall_at_fraction():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert recall_at_fraction(y, p, 0.2) == pytest.approx(0.5)


def test_jaccard():
    a = pd.DataFrame({"account_id": ["1", "2"], "action": ["x", "y"]})
    b = pd.DataFrame({"account_id": ["2", "3"], "action": ["y", "z"]})
    assert jaccard(a, b) == pytest.approx(1 / 3)
    assert jaccard(a, a) == 1.0


def test_simulation_uses_common_draws_and_matches_expectation(cfg):
    rng = np.random.default_rng(1)
    effects = draw_effects(cfg, 20000, rng)
    for key, spec in cfg.actions.items():
        expected = sum(spec.effects.values()) / 3
        assert effects[key].mean() == pytest.approx(expected, abs=0.005)
        assert effects[key].min() >= spec.effects["low"] - 1e-12
        assert effects[key].max() <= spec.effects["high"] + 1e-12

    pairs = _random_pairs(np.random.default_rng(2))
    budget = float(pairs["cost"].sum() * 0.3)
    selections = {
        "framework_exact": exact_selection(pairs, budget),
        "framework_greedy": greedy_selection(pairs, budget),
        "prediction_only": greedy_selection(pairs, budget),
        "value_weighted": greedy_selection(pairs, budget),
    }
    small = draw_effects(cfg, 200, np.random.default_rng(3))
    summary, comparison, draws = summarise_draws(selections, small, 200, budget)
    assert (comparison["probability_of_outperformance"] >= 0).all()
    assert (comparison["probability_of_outperformance"] <= 1).all()
    assert np.allclose(draws["framework_greedy"], draws["prediction_only"])


def test_full_coverage_cost_uses_best_action_per_account():
    pairs = pd.DataFrame(
        {
            "account_id": ["a", "a", "b"],
            "action": ["x", "y", "x"],
            "cost": [10.0, 99.0, 5.0],
            "net": [3.0, 8.0, -1.0],
        }
    )
    assert full_coverage_cost(pairs) == pytest.approx(99.0 + 5.0)


def test_end_to_end_pipeline(cfg):
    run(cfg, "all")
    tables = cfg.output_dir / "tables"
    for name in (
        "churn_reconciliation",
        "population_waterfall",
        "cv_summary",
        "cv_paired_differences",
        "calibration_curve",
        "eligibility_coverage",
        "optimisation_results",
        "recommendations",
        "simulation_summary",
        "probability_of_outperformance",
        "stability_summary",
        "sensitivity_one_at_a_time",
    ):
        assert (tables / f"{name}.csv").exists(), name
    assert (cfg.output_dir / "figures" / "net_benefit_by_budget.png").exists()

    optimisation = pd.read_csv(tables / "optimisation_results.csv")
    exact = optimisation[optimisation["strategy"] == "framework_exact"].set_index("budget_level")
    greedy = optimisation[optimisation["strategy"] == "framework_greedy"].set_index("budget_level")
    assert (exact["net_benefit_base_case"] >= greedy["net_benefit_base_case"] - 1e-6).all()
    assert (optimisation["spend"] <= optimisation["budget"] + 1e-6).all()

    summary = pd.read_csv(tables / "simulation_summary.csv")
    assert (summary["spend"] <= summary["budget"] + 1e-6).all()

    probabilities = pd.read_csv(tables / "oof_probabilities.csv")["probability"]
    assert probabilities.between(0, 1).all()

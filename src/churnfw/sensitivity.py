from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SCENARIOS, Config, Economics
from .decision import budgets, build_pairs, standard_pairs
from .optimise import (
    exact_selection,
    greedy_selection,
    prediction_only_selection,
    value_weighted_selection,
)
from .simulate import draw_effects, summarise_draws


def jaccard(first: pd.DataFrame, second: pd.DataFrame) -> float:
    a = set(zip(first["account_id"], first["action"]))
    b = set(zip(second["account_id"], second["action"]))
    union = a | b
    return len(a & b) / len(union) if union else float("nan")


def stability_tables(
    population: pd.DataFrame, probability: np.ndarray, flags: pd.DataFrame, cfg: Config
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_pairs = build_pairs(population, probability, flags, cfg)
    fixed_budgets = budgets(base_pairs, cfg.budget_levels)

    selections: dict[tuple[str, float], pd.DataFrame] = {}
    for scenario in SCENARIOS:
        pairs = build_pairs(population, probability, flags, cfg, scenario=scenario)
        for level, budget in fixed_budgets.items():
            selections[(scenario, level)] = exact_selection(pairs, budget)

    keys = list(selections)
    matrix = pd.DataFrame(
        [
            {
                "scenario_a": a[0],
                "budget_a": a[1],
                "scenario_b": b[0],
                "budget_b": b[1],
                "jaccard": jaccard(selections[a], selections[b]),
            }
            for a in keys
            for b in keys
        ]
    )

    rows = []
    levels = sorted(cfg.budget_levels)
    for scenario in SCENARIOS:
        for lower, upper in zip(levels[:-1], levels[1:]):
            rows.append(
                {
                    "comparison": "neighbouring budget levels",
                    "setting": scenario,
                    "a": lower,
                    "b": upper,
                    "jaccard": jaccard(selections[(scenario, lower)], selections[(scenario, upper)]),
                }
            )
    pairs_of_scenarios = [("low", "base"), ("base", "high"), ("low", "high")]
    for level in levels:
        for first, second in pairs_of_scenarios:
            rows.append(
                {
                    "comparison": "effect scenarios",
                    "setting": level,
                    "a": first,
                    "b": second,
                    "jaccard": jaccard(selections[(first, level)], selections[(second, level)]),
                }
            )
    return matrix, pd.DataFrame(rows)


def evaluate_setting(
    population: pd.DataFrame,
    probability: np.ndarray,
    flags: pd.DataFrame,
    cfg: Config,
    econ: Economics,
    evaluation_scale: float = 1.0,
) -> pd.DataFrame:
    pairs = build_pairs(population, probability, flags, cfg, econ=econ)
    standard = standard_pairs(population, probability, cfg, econ=econ)
    level_budgets = budgets(pairs, cfg.budget_levels)

    rng = np.random.default_rng(cfg.seed)
    effects = draw_effects(cfg, cfg.replications, rng, evaluation_scale)

    rows = []
    for level, budget in level_budgets.items():
        selections = {
            "framework_exact": exact_selection(pairs, budget),
            "framework_greedy": greedy_selection(pairs, budget),
            "prediction_only": prediction_only_selection(standard, budget),
            "value_weighted": value_weighted_selection(standard, budget),
        }
        summary, comparison, _ = summarise_draws(selections, effects, cfg.replications, budget)
        means = summary.set_index("strategy")["net_benefit_mean"]
        wins = comparison[comparison["framework"] == "framework_exact"].set_index("baseline")
        rows.append(
            {
                "budget_level": level,
                "net_exact": means["framework_exact"],
                "net_greedy": means["framework_greedy"],
                "net_prediction_only": means["prediction_only"],
                "net_value_weighted": means["value_weighted"],
                "p_out_vs_prediction_only": wins.loc["prediction_only", "probability_of_outperformance"],
                "p_out_vs_value_weighted": wins.loc["value_weighted", "probability_of_outperformance"],
            }
        )
    return pd.DataFrame(rows)


def one_at_a_time(
    population: pd.DataFrame, probability: np.ndarray, flags: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    sens = cfg.sensitivity
    frames = []

    def record(parameter: str, level: str, table: pd.DataFrame) -> None:
        frames.append(table.assign(parameter=parameter, level=level))

    base = cfg.economics
    record("reference", "base", evaluate_setting(population, probability, flags, cfg, base))

    for value in sens["contribution_margin"]:
        econ = Economics(value, base.value_horizon_months, base.hourly_cost, base.discount_share, base.discount_months)
        record("contribution_margin", f"{value:g}", evaluate_setting(population, probability, flags, cfg, econ))
    for value in sens["hourly_cost"]:
        econ = Economics(base.contribution_margin, base.value_horizon_months, value, base.discount_share, base.discount_months)
        record("hourly_cost", f"{value:g}", evaluate_setting(population, probability, flags, cfg, econ))
    for value in sens["value_horizon_months"]:
        econ = Economics(base.contribution_margin, value, base.hourly_cost, base.discount_share, base.discount_months)
        record("value_horizon_months", f"{value:g}", evaluate_setting(population, probability, flags, cfg, econ))
    for share, months in sens["discount"]:
        econ = Economics(base.contribution_margin, base.value_horizon_months, base.hourly_cost, share, months)
        record("discount", f"{share:g} for {months} months", evaluate_setting(population, probability, flags, cfg, econ))
    for scale in sens["effect_scale"]:
        record("effect_scale", f"{scale:g}", evaluate_setting(population, probability, flags, cfg, base, scale))

    table = pd.concat(frames, ignore_index=True)
    table["advantage_over_prediction_only"] = table["net_exact"] - table["net_prediction_only"]
    columns = ["parameter", "level", "budget_level"] + [
        c for c in table.columns if c not in ("parameter", "level", "budget_level")
    ]
    return table[columns]

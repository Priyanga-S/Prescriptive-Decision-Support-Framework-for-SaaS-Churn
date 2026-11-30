from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

STRATEGIES = ["framework_exact", "framework_greedy", "prediction_only", "value_weighted"]
FRAMEWORK = ("framework_exact", "framework_greedy")
BASELINES = ("prediction_only", "value_weighted")


def draw_effects(cfg: Config, replications: int, rng: np.random.Generator, scale: float = 1.0) -> dict[str, np.ndarray]:
    draws = {}
    for key, spec in cfg.actions.items():
        low, base, high = (spec.effects[s] * scale for s in ("low", "base", "high"))
        low, base, high = (min(v, 1.0) for v in (low, base, high))
        draws[key] = rng.triangular(low, base, high, size=replications) if high > low else np.full(replications, base)
    return draws


def net_benefit_draws(selection: pd.DataFrame, effects: dict[str, np.ndarray], replications: int) -> tuple[np.ndarray, np.ndarray]:
    gross = np.zeros(replications)
    if selection.empty:
        return gross.copy(), gross
    weights = (selection["p"] * selection["value"]).groupby(selection["action"]).sum()
    for action, weight in weights.items():
        gross += weight * effects[action]
    net = gross - selection["cost"].sum()
    return net, gross


def base_case_net(selection: pd.DataFrame) -> float:
    return float(selection["net"].sum()) if len(selection) else 0.0


def optimality_gap(exact: pd.DataFrame, greedy: pd.DataFrame) -> float:
    exact_net = base_case_net(exact)
    if exact_net <= 0:
        return float("nan")
    return (exact_net - base_case_net(greedy)) / exact_net


def summarise_draws(
    selections: dict[str, pd.DataFrame],
    effects: dict[str, np.ndarray],
    replications: int,
    budget: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    net: dict[str, np.ndarray] = {}
    gross: dict[str, np.ndarray] = {}
    for strategy, selection in selections.items():
        net[strategy], gross[strategy] = net_benefit_draws(selection, effects, replications)

    rows = []
    for strategy, selection in selections.items():
        values = net[strategy]
        spend = float(selection["cost"].sum()) if len(selection) else 0.0
        rows.append(
            {
                "strategy": strategy,
                "accounts_treated": len(selection),
                "spend": spend,
                "budget": budget,
                "budget_utilisation": spend / budget if budget > 0 else float("nan"),
                "net_benefit_base_case": base_case_net(selection),
                "net_benefit_mean": float(values.mean()),
                "net_benefit_sd": float(values.std(ddof=1)) if replications > 1 else float("nan"),
                "net_benefit_p05": float(np.percentile(values, 5)),
                "net_benefit_p95": float(np.percentile(values, 95)),
                "probability_net_negative": float((values < 0).mean()),
                "contribution_protected_mean": float(gross[strategy].mean()),
            }
        )
    summary = pd.DataFrame(rows)

    comparison = []
    for framework in FRAMEWORK:
        if framework not in net:
            continue
        for baseline in BASELINES:
            if baseline not in net:
                continue
            wins = net[framework] > net[baseline]
            comparison.append(
                {
                    "framework": framework,
                    "baseline": baseline,
                    "probability_of_outperformance": float(wins.mean()),
                    "mean_advantage": float((net[framework] - net[baseline]).mean()),
                    "standard_error": float(np.sqrt(wins.mean() * (1 - wins.mean()) / replications)),
                }
            )
    return summary, pd.DataFrame(comparison), net

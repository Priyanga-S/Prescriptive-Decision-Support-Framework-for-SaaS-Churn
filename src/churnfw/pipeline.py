from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import modelling, reporting
from .churn_definition import account_churn, reconciliation_table
from .config import Config
from .decision import (
    account_value,
    break_even_table,
    budgets,
    build_pairs,
    coverage_table,
    eligibility,
    standard_pairs,
)
from .features import FEATURE_GROUPS, build_snapshot
from .loader import data_audit, data_end_date, load_tables
from .optimise import (
    exact_selection,
    greedy_selection,
    prediction_only_selection,
    selection_checks,
    timed,
    value_weighted_selection,
)
from .sensitivity import one_at_a_time, stability_tables
from .simulate import draw_effects, optimality_gap, summarise_draws

log = logging.getLogger(__name__)

STAGES = ["prepare", "predict", "decide", "simulate", "sensitivity", "report"]


@dataclass
class Paths:
    root: Path

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def work(self) -> Path:
        return self.root / "work"

    def create(self) -> None:
        for folder in (self.tables, self.figures, self.work):
            folder.mkdir(parents=True, exist_ok=True)


def _save_table(paths: Paths, name: str, frame: pd.DataFrame, result_type: str | None = None) -> None:
    if result_type:
        frame = frame.assign(result_type=result_type)
    frame.to_csv(paths.tables / f"{name}.csv", index=False)


def _dump(paths: Paths, name: str, obj) -> None:
    with open(paths.work / f"{name}.pkl", "wb") as handle:
        pickle.dump(obj, handle)


def _load(paths: Paths, name: str):
    target = paths.work / f"{name}.pkl"
    if not target.exists():
        raise FileNotFoundError(f"{target} is missing; run the earlier stages first")
    with open(target, "rb") as handle:
        return pickle.load(handle)


def run_prepare(cfg: Config, paths: Paths) -> None:
    tables = load_tables(cfg)
    audit, checks = data_audit(tables)
    _save_table(paths, "data_audit", audit, "observed")
    _save_table(paths, "data_checks", checks, "observed")

    churn = account_churn(tables, cfg.churn_definition)
    _save_table(paths, "churn_reconciliation", reconciliation_table(churn), "observed")

    snapshot = build_snapshot(tables, churn, cfg)
    _save_table(paths, "population_waterfall", snapshot.waterfall, "observed")
    _save_table(paths, "class_balance", snapshot.class_balance, "observed")

    population = snapshot.population
    groups = pd.DataFrame(
        [(group, column) for group, columns in FEATURE_GROUPS.items() for column in columns],
        columns=["group", "feature"],
    )
    groups["missing_share"] = groups["feature"].map(population[groups["feature"]].isna().mean())
    _save_table(paths, "feature_groups", groups, "observed")

    meta = {
        "snapshot_date": str(cfg.snapshot_date.date()),
        "window_end": str(cfg.window_end.date()),
        "data_end_date": str(data_end_date(tables).date()),
        "churn_definition": cfg.churn_definition,
        "accounts": int(len(population)),
        "churners_in_window": int(population["y"].sum()),
    }
    (paths.root / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if cfg.window_end > data_end_date(tables):
        log.warning("The label window extends beyond the last date in the data (%s)", meta["data_end_date"])

    _dump(paths, "population", population)
    log.info("Population: %d accounts, %d churners", len(population), meta["churners_in_window"])


def run_predict(cfg: Config, paths: Paths) -> None:
    population = _load(paths, "population")
    results = modelling.run_prediction(population, cfg)

    _save_table(paths, "cv_fold_metrics", results.fold_metrics, "observed")
    _save_table(paths, "cv_summary", results.summary, "observed")
    _save_table(paths, "cv_paired_differences", results.paired, "observed")

    y = population["y"].to_numpy()
    probability = modelling.averaged_oof(results)
    fraction = float(cfg.prediction["recall_fraction"])
    pooled = pd.DataFrame([modelling.pooled_metrics(y, probability, fraction)])
    pooled.insert(0, "model", results.selected_model)
    pooled.insert(0, "config", results.selected_config)
    _save_table(paths, "selected_model_pooled_metrics", pooled, "observed")
    _save_table(
        paths,
        "calibration_curve",
        modelling.calibration_table(y, probability, int(cfg.prediction["calibration_bins"])),
        "observed",
    )
    _save_table(
        paths,
        "feature_importance",
        modelling.feature_importance(population, cfg, results.selected_config, results.selected_model),
        "observed",
    )
    _save_table(
        paths,
        "oof_probabilities",
        pd.DataFrame({"account_id": population["account_id"], "churned_in_window": y, "probability": probability}),
        "observed",
    )
    (paths.root / "selected_model.json").write_text(
        json.dumps({"config": results.selected_config, "model": results.selected_model}, indent=2),
        encoding="utf-8",
    )
    _dump(paths, "probability", probability)
    log.info("Selected %s / %s", results.selected_config, results.selected_model)


def _action_labels(cfg: Config) -> dict[str, str]:
    return {key: spec.label for key, spec in cfg.actions.items()}


def run_decide(cfg: Config, paths: Paths) -> None:
    population = _load(paths, "population")
    probability = _load(paths, "probability")

    value = pd.Series(account_value(population["mrr"].to_numpy(), cfg.economics), index=population.index)
    elig = eligibility(population, value, cfg)
    _save_table(paths, "eligibility_coverage", coverage_table(elig, cfg), "observed")

    pairs = build_pairs(population, probability, elig.flags, cfg)
    standard = standard_pairs(population, probability, cfg)
    _save_table(paths, "break_even_effects", break_even_table(pairs, cfg), "assumed")

    level_budgets = budgets(pairs, cfg.all_budget_levels)
    labels = _action_labels(cfg)
    selections: dict[float, dict[str, pd.DataFrame]] = {}
    rows = []
    recommendation_frames = []

    for level, budget in level_budgets.items():
        exact, exact_time = timed(exact_selection, pairs, budget)
        greedy, greedy_time = timed(greedy_selection, pairs, budget)
        chosen = {
            "framework_exact": exact,
            "framework_greedy": greedy,
            "prediction_only": prediction_only_selection(standard, budget),
            "value_weighted": value_weighted_selection(standard, budget),
        }
        for name, selection in chosen.items():
            selection_checks(selection, budget, one_per_account=True)
        if exact["net"].sum() + 1e-6 < greedy["net"].sum():
            raise AssertionError("Exact selection is worse than greedy selection")
        selections[level] = chosen

        gap = optimality_gap(exact, greedy)
        for name, selection in chosen.items():
            rows.append(
                {
                    "budget_level": level,
                    "budget": budget,
                    "strategy": name,
                    "accounts_treated": len(selection),
                    "spend": float(selection["cost"].sum()),
                    "net_benefit_base_case": float(selection["net"].sum()),
                    "expected_benefit_base_case": float(selection["benefit"].sum()),
                    "runtime_seconds": exact_time if name == "framework_exact" else (
                        greedy_time if name == "framework_greedy" else np.nan
                    ),
                    "optimality_gap_greedy_vs_exact": gap if name == "framework_greedy" else np.nan,
                }
            )

        if level in cfg.budget_levels:
            reasons = [elig.reasons.iloc[r][a] for r, a in zip(exact["row"], exact["action"])]
            table = exact.assign(
                budget_level=level,
                recommended_action=exact["action"].map(labels),
                eligibility_basis=reasons,
            )
            recommendation_frames.append(
                table[
                    [
                        "budget_level",
                        "account_id",
                        "recommended_action",
                        "p",
                        "value",
                        "cost",
                        "benefit",
                        "net",
                        "eligibility_basis",
                    ]
                ].rename(
                    columns={
                        "p": "churn_probability",
                        "value": "account_value",
                        "benefit": "expected_benefit",
                        "net": "net_benefit",
                    }
                )
            )

    _save_table(paths, "optimisation_results", pd.DataFrame(rows), "assumed")
    recommendations = pd.concat(recommendation_frames, ignore_index=True).sort_values(
        ["budget_level", "net_benefit"], ascending=[True, False]
    )
    _save_table(paths, "recommendations", recommendations, "assumed")

    mix = []
    for level, chosen in selections.items():
        counts = chosen["framework_exact"]["action"].map(labels).value_counts()
        for action, count in counts.items():
            mix.append({"budget_level": level, "action": action, "accounts": int(count)})
    _save_table(paths, "action_mix", pd.DataFrame(mix), "assumed")

    inputs = pd.DataFrame(
        {
            "account_id": population["account_id"],
            "churn_probability": probability,
            "account_value": value.to_numpy(),
            "mrr": population["mrr"],
        }
    ).join(elig.flags.add_prefix("eligible_"))
    _save_table(paths, "decision_inputs", inputs, "assumed")

    _dump(
        paths,
        "decision",
        {
            "flags": elig.flags,
            "pairs": pairs,
            "standard": standard,
            "budgets": level_budgets,
            "selections": selections,
        },
    )


def run_simulate(cfg: Config, paths: Paths) -> None:
    decision = _load(paths, "decision")
    rng = np.random.default_rng(cfg.seed)
    effects = draw_effects(cfg, cfg.replications, rng)

    summaries, comparisons, draws = [], [], {}
    for level, chosen in decision["selections"].items():
        budget = decision["budgets"][level]
        summary, comparison, net = summarise_draws(chosen, effects, cfg.replications, budget)
        summaries.append(summary.assign(budget_level=level))
        comparisons.append(comparison.assign(budget_level=level))
        draws[level] = net

    _save_table(paths, "simulation_summary", pd.concat(summaries, ignore_index=True), "simulated")
    _save_table(paths, "probability_of_outperformance", pd.concat(comparisons, ignore_index=True), "simulated")
    effects_table = pd.DataFrame({cfg.actions[k].label: v for k, v in effects.items()})
    _save_table(paths, "simulated_effects", effects_table, "assumed")
    _dump(paths, "simulation_draws", draws)


def run_sensitivity(cfg: Config, paths: Paths) -> None:
    population = _load(paths, "population")
    probability = _load(paths, "probability")
    flags = _load(paths, "decision")["flags"]

    matrix, summary = stability_tables(population, probability, flags, cfg)
    _save_table(paths, "stability_matrix", matrix, "assumed")
    _save_table(paths, "stability_summary", summary, "assumed")
    _save_table(paths, "sensitivity_one_at_a_time", one_at_a_time(population, probability, flags, cfg), "simulated")


def run_report(cfg: Config, paths: Paths) -> None:
    reporting.make_figures(cfg, paths.tables, paths.figures, paths.work)


RUNNERS = {
    "prepare": run_prepare,
    "predict": run_predict,
    "decide": run_decide,
    "simulate": run_simulate,
    "sensitivity": run_sensitivity,
    "report": run_report,
}


def run(cfg: Config, stage: str = "all") -> None:
    paths = Paths(cfg.output_dir)
    paths.create()
    stages = STAGES if stage == "all" else [stage]
    for name in stages:
        log.info("Stage: %s", name)
        RUNNERS[name](cfg, paths)
    log.info("Outputs written to %s", cfg.output_dir)

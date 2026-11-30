from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import Config

CONFIG_LABELS = {
    "i_general": "(i)",
    "ii_general_plus_subscription": "(ii)",
    "iii_general_plus_usage": "(iii)",
    "iv_general_plus_support": "(iv)",
    "v_general_plus_all_saas": "(v)",
}
STRATEGY_LABELS = {
    "framework_exact": "Framework, exact",
    "framework_greedy": "Framework, greedy",
    "prediction_only": "Prediction-only",
    "value_weighted": "Probability x value",
}
COLOURS = {
    "framework_exact": "#1f4e79",
    "framework_greedy": "#4f9bd9",
    "prediction_only": "#c0504d",
    "value_weighted": "#e6a23c",
}


def _save(fig, folder: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=200)
    plt.close(fig)


def _read(tables: Path, name: str) -> pd.DataFrame | None:
    target = tables / f"{name}.csv"
    return pd.read_csv(target) if target.exists() else None


def _percent(level: float) -> str:
    return f"{level:.0%}"


def _predictive_figures(tables: Path, figures: Path) -> None:
    folds = _read(tables, "cv_fold_metrics")
    if folds is not None:
        models = [m for m in folds["model"].unique()]
        fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4), sharey=True, squeeze=False)
        for axis, model in zip(axes[0], models):
            subset = folds[folds["model"] == model]
            order = [c for c in CONFIG_LABELS if c in set(subset["config"])]
            data = [subset.loc[subset["config"] == c, "pr_auc"] for c in order]
            axis.boxplot(data, tick_labels=[CONFIG_LABELS[c] for c in order])
            axis.set_title(model.replace("_", " "))
            axis.set_xlabel("Feature configuration")
        axes[0][0].set_ylabel("PR-AUC (observed, test folds)")
        _save(fig, figures, "predictive_pr_auc_by_configuration")

    curve = _read(tables, "calibration_curve")
    if curve is not None:
        fig, axis = plt.subplots(figsize=(4.5, 4.5))
        axis.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
        axis.plot(curve["mean_predicted"], curve["observed_rate"], marker="o", color=COLOURS["framework_exact"])
        axis.set_xlabel("Mean predicted probability")
        axis.set_ylabel("Observed churn rate")
        axis.set_title("Calibration of out-of-fold probabilities (observed)")
        limit = float(max(curve["mean_predicted"].max(), curve["observed_rate"].max())) * 1.1
        axis.set_xlim(0, limit)
        axis.set_ylim(0, limit)
        _save(fig, figures, "calibration_curve")

    importance = _read(tables, "feature_importance")
    if importance is not None and len(importance):
        top = importance.head(15).iloc[::-1]
        fig, axis = plt.subplots(figsize=(7, 5))
        axis.barh(top["feature"].str.replace("num__", "").str.replace("cat__", ""), top["value"], color="#4f9bd9")
        axis.set_xlabel(top["kind"].iloc[0].replace("_", " "))
        axis.set_title("Largest effects in the selected model (observed, descriptive)")
        _save(fig, figures, "feature_importance")


def _decision_figures(tables: Path, figures: Path) -> None:
    inputs = _read(tables, "decision_inputs")
    if inputs is not None:
        fig, axis = plt.subplots(figsize=(6, 4))
        axis.hist(inputs["account_value"], bins=30, color="#4f9bd9")
        axis.set_xlabel("Account value (assumed margin and horizon)")
        axis.set_ylabel("Accounts")
        axis.set_title("Distribution of account value")
        _save(fig, figures, "account_value_distribution")

    mix = _read(tables, "action_mix")
    if mix is not None and len(mix):
        wide = mix.pivot_table(index="budget_level", columns="action", values="accounts", fill_value=0)
        fig, axis = plt.subplots(figsize=(7, 4.2))
        wide.plot(kind="bar", stacked=True, ax=axis, colormap="tab20")
        axis.set_xticklabels([_percent(v) for v in wide.index], rotation=0)
        axis.set_xlabel("Budget level (share of full-coverage cost)")
        axis.set_ylabel("Accounts treated")
        axis.set_title("Actions selected by the exact method (assumed effects)")
        axis.legend(fontsize=8, title=None)
        _save(fig, figures, "action_mix_by_budget")


def _simulation_figures(tables: Path, figures: Path, work: Path) -> None:
    summary = _read(tables, "simulation_summary")
    if summary is None:
        return
    fig, axis = plt.subplots(figsize=(7, 4.5))
    for strategy, label in STRATEGY_LABELS.items():
        part = summary[summary["strategy"] == strategy].sort_values("budget_level")
        axis.plot(part["budget_level"], part["net_benefit_mean"], marker="o", label=label, color=COLOURS[strategy])
        axis.fill_between(
            part["budget_level"], part["net_benefit_p05"], part["net_benefit_p95"], alpha=0.12, color=COLOURS[strategy]
        )
    axis.set_xlabel("Budget level (share of full-coverage cost)")
    axis.set_ylabel("Net benefit (simulated; mean and 5-95% range)")
    axis.set_xticks(sorted(summary["budget_level"].unique()))
    axis.set_xticklabels([_percent(v) for v in sorted(summary["budget_level"].unique())])
    axis.legend()
    axis.set_title("Net benefit by strategy and budget (simulated, assumed effects)")
    _save(fig, figures, "net_benefit_by_budget")

    target = work / "simulation_draws.pkl"
    if target.exists():
        with open(target, "rb") as handle:
            draws = pickle.load(handle)
        levels = sorted(draws)
        fig, axes = plt.subplots(1, len(levels), figsize=(3.6 * len(levels), 4.2), sharey=False, squeeze=False)
        for axis, level in zip(axes[0], levels):
            names = list(STRATEGY_LABELS)
            axis.boxplot([draws[level][n] for n in names], tick_labels=["Exact", "Greedy", "Pred.", "P x V"], showfliers=False)
            axis.set_title(f"Budget {_percent(level)}")
            axis.axhline(0, color="grey", linewidth=0.8)
        axes[0][0].set_ylabel("Simulated net benefit")
        _save(fig, figures, "simulated_net_benefit_boxplots")

    outperformance = _read(tables, "probability_of_outperformance")
    if outperformance is not None:
        exact = outperformance[outperformance["framework"] == "framework_exact"]
        fig, axis = plt.subplots(figsize=(6, 4))
        for baseline, part in exact.groupby("baseline"):
            part = part.sort_values("budget_level")
            axis.plot(part["budget_level"], part["probability_of_outperformance"], marker="o", label=STRATEGY_LABELS[baseline], color=COLOURS[baseline])
        axis.set_ylim(0, 1.02)
        axis.set_xlabel("Budget level")
        axis.set_ylabel("Probability of outperformance (simulated)")
        axis.set_title("Exact framework against baselines")
        axis.legend()
        _save(fig, figures, "probability_of_outperformance")


def _sensitivity_figures(cfg: Config, tables: Path, figures: Path) -> None:
    matrix = _read(tables, "stability_matrix")
    if matrix is not None:
        matrix["a"] = matrix["scenario_a"] + " " + matrix["budget_a"].map(_percent)
        matrix["b"] = matrix["scenario_b"] + " " + matrix["budget_b"].map(_percent)
        order = list(dict.fromkeys(matrix["a"]))
        grid = matrix.pivot(index="a", columns="b", values="jaccard").reindex(index=order, columns=order)
        fig, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(grid.to_numpy(), vmin=0, vmax=1, cmap="Blues")
        axis.set_xticks(range(len(order)))
        axis.set_xticklabels(order, rotation=60, ha="right", fontsize=8)
        axis.set_yticks(range(len(order)))
        axis.set_yticklabels(order, fontsize=8)
        for i in range(len(order)):
            for j in range(len(order)):
                axis.text(j, i, f"{grid.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(image, ax=axis, label="Jaccard overlap")
        axis.set_title("Stability of recommended pairs (assumed effects)")
        _save(fig, figures, "stability_heatmap")

    oat = _read(tables, "sensitivity_one_at_a_time")
    if oat is None:
        return
    level = float(cfg.sensitivity["budget_level_for_tornado"])
    at_level = oat[np.isclose(oat["budget_level"], level)]
    reference = at_level[at_level["parameter"] == "reference"]["advantage_over_prediction_only"].iloc[0]
    rows = []
    for parameter, part in at_level[at_level["parameter"] != "reference"].groupby("parameter"):
        rows.append((parameter, part["advantage_over_prediction_only"].min(), part["advantage_over_prediction_only"].max()))
    rows.sort(key=lambda r: r[2] - r[1])
    fig, axis = plt.subplots(figsize=(7, 3.8))
    for position, (parameter, low, high) in enumerate(rows):
        axis.barh(position, high - low, left=low, color="#4f9bd9")
    axis.axvline(reference, color="black", linewidth=1)
    axis.axvline(0, color="grey", linestyle="--", linewidth=0.8)
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([r[0].replace("_", " ") for r in rows])
    axis.set_xlabel("Mean net benefit of exact framework minus prediction-only (simulated)")
    axis.set_title(f"One-at-a-time sensitivity at {_percent(level)} budget")
    _save(fig, figures, "sensitivity_tornado")

    scale = oat[oat["parameter"] == "effect_scale"].copy()
    if len(scale):
        scale["level"] = scale["level"].astype(float)
        fig, axis = plt.subplots(figsize=(6, 4))
        for budget_level, part in scale.groupby("budget_level"):
            part = part.sort_values("level")
            axis.plot(part["level"], part["p_out_vs_prediction_only"], marker="o", label=f"Budget {_percent(budget_level)}")
        axis.set_ylim(0, 1.02)
        axis.set_xlabel("Scale applied to true effects (decisions use base effects)")
        axis.set_ylabel("Probability of outperformance (simulated)")
        axis.legend()
        axis.set_title("Exact framework against prediction-only targeting")
        _save(fig, figures, "outperformance_by_effect_scale")


def make_figures(cfg: Config, tables: Path, figures: Path, work: Path) -> None:
    figures.mkdir(parents=True, exist_ok=True)
    _predictive_figures(tables, figures)
    _decision_figures(tables, figures)
    _simulation_figures(tables, figures, work)
    _sensitivity_figures(cfg, tables, figures)

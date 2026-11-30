from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

CHURN_DEFINITIONS = ("flag_and_event", "flag_or_all_subscriptions_ended")
SCENARIOS = ("low", "base", "high")
REQUIRED_ACTIONS = ("outreach", "onboarding", "escalation", "plan_adjustment", "adoption")


@dataclass(frozen=True)
class Economics:
    contribution_margin: float
    value_horizon_months: int
    hourly_cost: float
    discount_share: float
    discount_months: int


@dataclass(frozen=True)
class ActionSpec:
    key: str
    label: str
    kind: str
    hours: float | None
    effects: dict[str, float]

    def effect(self, scenario: str = "base", scale: float = 1.0) -> float:
        return min(1.0, self.effects[scenario] * scale)


@dataclass
class Config:
    root: Path
    raw_dir: Path
    output_dir: Path
    files: dict[str, str]
    seed: int
    n_jobs: int
    snapshot_date: pd.Timestamp
    window_months: int
    churn_definition: str
    require_active_subscription: bool
    high_priority_values: list[str]
    prediction: dict[str, Any]
    economics: Economics
    actions: dict[str, ActionSpec]
    eligibility: dict[str, float]
    budget_levels: list[float]
    reference_level: float
    replications: int
    standard_action: str
    sensitivity: dict[str, Any]

    @property
    def window_end(self) -> pd.Timestamp:
        return self.snapshot_date + pd.DateOffset(months=self.window_months)

    @property
    def all_budget_levels(self) -> list[float]:
        return sorted({*self.budget_levels, self.reference_level})

    def with_economics(self, **changes: Any) -> Config:
        return replace(self, economics=replace(self.economics, **changes))


def _parse_actions(raw: dict[str, Any]) -> dict[str, ActionSpec]:
    if set(raw) != set(REQUIRED_ACTIONS):
        raise ValueError(f"actions must be exactly {list(REQUIRED_ACTIONS)}")
    actions = {}
    for key, spec in raw.items():
        kind = spec["kind"]
        if kind not in ("staff", "discount"):
            raise ValueError(f"Action '{key}' has unknown kind '{kind}'")
        if kind == "staff" and spec.get("hours") is None:
            raise ValueError(f"Action '{key}' needs staff hours")
        effects = {s: float(spec["effect"][s]) for s in SCENARIOS}
        if not effects["low"] <= effects["base"] <= effects["high"]:
            raise ValueError(f"Effects of '{key}' must satisfy low <= base <= high")
        actions[key] = ActionSpec(key, spec["label"], kind, spec.get("hours"), effects)
    return actions


def load_config(
    path: str | Path,
    snapshot: str | None = None,
    churn_definition: str | None = None,
    output_tag: str | None = None,
) -> Config:
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    root = path.parent

    snap = raw["snapshot"]
    definition = churn_definition or snap["churn_definition"]
    if definition not in CHURN_DEFINITIONS:
        raise ValueError(f"churn_definition must be one of {CHURN_DEFINITIONS}")

    output_dir = root / raw["paths"]["output_dir"]
    if output_tag:
        output_dir = output_dir / output_tag

    actions = _parse_actions(raw["actions"])
    standard = raw["simulation"]["standard_action"]
    if standard not in actions:
        raise ValueError(f"standard_action '{standard}' is not a defined action")

    econ = raw["economics"]
    return Config(
        root=root,
        raw_dir=root / raw["paths"]["raw_dir"],
        output_dir=output_dir,
        files=dict(raw["files"]),
        seed=int(raw["seed"]),
        n_jobs=int(raw.get("n_jobs", -1)),
        snapshot_date=pd.Timestamp(snapshot or snap["date"]),
        window_months=int(snap["window_months"]),
        churn_definition=definition,
        require_active_subscription=bool(snap["require_active_subscription"]),
        high_priority_values=[str(v).lower() for v in snap["high_priority_values"]],
        prediction=dict(raw["prediction"]),
        economics=Economics(
            contribution_margin=float(econ["contribution_margin"]),
            value_horizon_months=int(econ["value_horizon_months"]),
            hourly_cost=float(econ["hourly_cost"]),
            discount_share=float(econ["discount_share"]),
            discount_months=int(econ["discount_months"]),
        ),
        actions=actions,
        eligibility=dict(raw["eligibility"]),
        budget_levels=[float(v) for v in raw["budget"]["levels"]],
        reference_level=float(raw["budget"]["reference_level"]),
        replications=int(raw["simulation"]["replications"]),
        standard_action=standard,
        sensitivity=dict(raw["sensitivity"]),
    )

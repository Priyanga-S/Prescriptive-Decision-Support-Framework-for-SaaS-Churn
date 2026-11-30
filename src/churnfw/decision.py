from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ActionSpec, Config, Economics


def account_value(mrr: pd.Series | np.ndarray, econ: Economics) -> pd.Series | np.ndarray:
    return mrr * econ.contribution_margin * econ.value_horizon_months


def action_cost(spec: ActionSpec, mrr: pd.Series | np.ndarray, econ: Economics):
    if spec.kind == "staff":
        return np.full(len(mrr), spec.hours * econ.hourly_cost, dtype=float)
    return econ.discount_share * np.asarray(mrr, dtype=float) * econ.discount_months


@dataclass
class Eligibility:
    flags: pd.DataFrame
    reasons: pd.DataFrame


def eligibility(population: pd.DataFrame, value: pd.Series, cfg: Config) -> Eligibility:
    q = cfg.eligibility
    low, mid, high = q["lower_quantile"], q["middle_quantile"], q["upper_quantile"]
    sat_q = q["low_satisfaction_quantile"]
    renewal_window = q["renewal_window_days"]
    pop = population

    def quantile(column: str, level: float) -> float:
        return float(pop[column].quantile(level))

    conditions: dict[str, dict[str, pd.Series]] = {}

    high_value = value >= value.quantile(mid)
    declining = pop["usage_trend"] < 0
    low_activity = pop["usage_30d"] <= quantile("usage_30d", mid)
    conditions["outreach"] = {
        "value at or above median": high_value,
        "usage declining": declining,
        "usage at or below median": low_activity,
    }
    outreach = high_value & (declining | low_activity)

    new_account = pop["tenure_days"] <= quantile("tenure_days", low)
    low_usage = pop["usage_90d"] <= quantile("usage_90d", low)
    narrow = pop["n_features"] <= quantile("n_features", low)
    conditions["onboarding"] = {
        "recent sign-up": new_account,
        "lowest-quartile usage": low_usage,
        "lowest-quartile feature breadth": narrow,
    }
    onboarding = new_account | low_usage | narrow

    escalated = pop["escalation_count"] >= 1
    priority = pop["high_priority_share"] >= quantile("high_priority_share", high)
    slow = pop["mean_first_response_hours"] >= quantile("mean_first_response_hours", high)
    unhappy = pop["mean_satisfaction"] <= quantile("mean_satisfaction", sat_q)
    priority = priority & (pop["high_priority_share"] > 0)
    conditions["escalation"] = {
        "escalated ticket": escalated,
        "high share of high-priority tickets": priority,
        "slow first response": slow.fillna(False),
        "low satisfaction": unhappy.fillna(False),
    }
    escalation = escalated | priority | slow.fillna(False) | unhappy.fillna(False)

    downgrade = pop["recent_downgrade"] > 0
    renewal_soon = pop["days_to_renewal"] <= renewal_window
    no_auto = pop["auto_renew_share"] == 0
    conditions["plan_adjustment"] = {
        "recent downgrade": downgrade,
        "auto-renewal off with renewal due": no_auto & renewal_soon.fillna(False),
    }
    plan = downgrade | (no_auto & renewal_soon.fillna(False))

    narrow_mid = pop["n_features"] <= quantile("n_features", mid)
    active = pop["usage_30d"] >= quantile("usage_30d", low)
    conditions["adoption"] = {
        "feature breadth at or below median": narrow_mid,
        "usage above lower quartile": active,
    }
    adoption = narrow_mid & active

    flags = pd.DataFrame(
        {
            "outreach": outreach,
            "onboarding": onboarding,
            "escalation": escalation,
            "plan_adjustment": plan,
            "adoption": adoption,
        }
    ).fillna(False)
    flags = flags.astype(bool)
    flags.index = pop.index

    reasons = pd.DataFrame(index=pop.index)
    for action, checks in conditions.items():
        names = list(checks)
        matrix = pd.concat([checks[n].fillna(False).astype(bool) for n in names], axis=1)
        matrix.columns = names
        reasons[action] = matrix.apply(lambda row: "; ".join(n for n in names if row[n]), axis=1)
    return Eligibility(flags, reasons)


def coverage_table(elig: Eligibility, cfg: Config) -> pd.DataFrame:
    flags = elig.flags
    table = pd.DataFrame(
        {
            "action": [cfg.actions[a].label for a in flags.columns],
            "eligible_accounts": flags.sum().to_numpy(),
            "share_of_accounts": flags.mean().to_numpy(),
        }
    )
    per_account = flags.sum(axis=1).value_counts().sort_index()
    extra = pd.DataFrame(
        {
            "action": [f"accounts with {n} eligible action(s)" for n in per_account.index],
            "eligible_accounts": per_account.to_numpy(),
            "share_of_accounts": per_account.to_numpy() / len(flags),
        }
    )
    return pd.concat([table, extra], ignore_index=True)


def build_pairs(
    population: pd.DataFrame,
    probability: np.ndarray,
    flags: pd.DataFrame,
    cfg: Config,
    econ: Economics | None = None,
    scenario: str = "base",
    effect_scale: float = 1.0,
) -> pd.DataFrame:
    econ = econ or cfg.economics
    mrr = population["mrr"].to_numpy()
    value = np.asarray(account_value(mrr, econ), dtype=float)
    frames = []
    for key, spec in cfg.actions.items():
        mask = flags[key].to_numpy()
        if not mask.any():
            continue
        cost = action_cost(spec, mrr, econ)
        effect = spec.effect(scenario, effect_scale)
        part = pd.DataFrame(
            {
                "row": np.flatnonzero(mask),
                "account_id": population["account_id"].to_numpy()[mask],
                "action": key,
                "p": probability[mask],
                "value": value[mask],
                "cost": cost[mask],
                "effect": effect,
            }
        )
        frames.append(part)
    pairs = pd.concat(frames, ignore_index=True)
    pairs["benefit"] = pairs["p"] * pairs["effect"] * pairs["value"]
    pairs["net"] = pairs["benefit"] - pairs["cost"]
    return pairs


def standard_pairs(
    population: pd.DataFrame,
    probability: np.ndarray,
    cfg: Config,
    econ: Economics | None = None,
    scenario: str = "base",
    effect_scale: float = 1.0,
) -> pd.DataFrame:
    econ = econ or cfg.economics
    spec = cfg.actions[cfg.standard_action]
    mrr = population["mrr"].to_numpy()
    value = np.asarray(account_value(mrr, econ), dtype=float)
    pairs = pd.DataFrame(
        {
            "row": np.arange(len(population)),
            "account_id": population["account_id"].to_numpy(),
            "action": spec.key,
            "p": probability,
            "value": value,
            "cost": action_cost(spec, mrr, econ),
            "effect": spec.effect(scenario, effect_scale),
        }
    )
    pairs["benefit"] = pairs["p"] * pairs["effect"] * pairs["value"]
    pairs["net"] = pairs["benefit"] - pairs["cost"]
    return pairs


def full_coverage_cost(pairs: pd.DataFrame) -> float:
    best = pairs.sort_values(["account_id", "net"], ascending=[True, False], kind="stable")
    best = best.drop_duplicates("account_id", keep="first")
    return float(best["cost"].sum())


def budgets(pairs: pd.DataFrame, levels: list[float]) -> dict[float, float]:
    full = full_coverage_cost(pairs)
    return {level: level * full for level in levels}


def break_even_table(pairs: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    frame = pairs.copy()
    frame["break_even_effect"] = frame["cost"] / (frame["p"] * frame["value"]).replace(0, np.nan)
    rows = []
    for key, group in frame.groupby("action"):
        spec = cfg.actions[key]
        be = group["break_even_effect"]
        rows.append(
            {
                "action": spec.label,
                "eligible_accounts": len(group),
                "median_break_even_effect": float(be.median()),
                "share_pairs_viable_at_low": float((be <= spec.effects["low"]).mean()),
                "share_pairs_viable_at_base": float((be <= spec.effects["base"]).mean()),
                "share_pairs_viable_at_high": float((be <= spec.effects["high"]).mean()),
            }
        )
    return pd.DataFrame(rows)

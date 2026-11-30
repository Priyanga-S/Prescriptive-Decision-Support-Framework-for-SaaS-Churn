from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .loader import Tables

DAYS_PER_MONTH = 30.4375

GENERAL = ["industry", "country", "referral_source", "tenure_days"]
SUBSCRIPTION = [
    "mrr",
    "seats",
    "n_subscriptions",
    "plan_tier",
    "billing_months_mean",
    "auto_renew_share",
    "trial_share",
    "upgrade_count",
    "downgrade_count",
    "recent_downgrade",
    "days_to_renewal",
]
USAGE = ["usage_30d", "usage_90d", "usage_trend", "n_features", "error_rate", "beta_share", "no_usage"]
SUPPORT = [
    "n_tickets",
    "high_priority_share",
    "mean_resolution_hours",
    "mean_first_response_hours",
    "mean_satisfaction",
    "satisfaction_missing",
    "escalation_count",
]
CATEGORICAL = ["industry", "country", "referral_source", "plan_tier"]

FEATURE_GROUPS = {
    "general": GENERAL,
    "subscription": SUBSCRIPTION,
    "usage": USAGE,
    "support": SUPPORT,
}

FEATURE_CONFIGS = {
    "i_general": ["general"],
    "ii_general_plus_subscription": ["general", "subscription"],
    "iii_general_plus_usage": ["general", "usage"],
    "iv_general_plus_support": ["general", "support"],
    "v_general_plus_all_saas": ["general", "subscription", "usage", "support"],
}


@dataclass
class Snapshot:
    population: pd.DataFrame
    waterfall: pd.DataFrame
    class_balance: pd.DataFrame

    @property
    def y(self) -> np.ndarray:
        return self.population["y"].to_numpy()


def config_columns(name: str) -> list[str]:
    columns: list[str] = []
    for group in FEATURE_CONFIGS[name]:
        columns.extend(FEATURE_GROUPS[group])
    return columns


def categorical_in(columns: list[str]) -> list[str]:
    return [c for c in columns if c in CATEGORICAL]


def numeric_in(columns: list[str]) -> list[str]:
    return [c for c in columns if c not in CATEGORICAL]


def _billing_months(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.lower()
    months = pd.Series(np.nan, index=series.index, dtype="float64")
    months[text.str.contains("month", na=False)] = 1.0
    months[text.str.contains("quarter", na=False)] = 3.0
    months[text.str.contains("semi|half", na=False)] = 6.0
    months[text.str.contains("annual|year", na=False)] = 12.0
    return months


def _mode(values: pd.Series):
    values = values.dropna()
    return values.mode().iat[0] if len(values) else np.nan


def _subscription_features(subs: pd.DataFrame, snapshot: pd.Timestamp, recent_days: int) -> pd.DataFrame:
    history = subs[subs["start_date"] <= snapshot]
    active = history[history["end_date"].isna() | (history["end_date"] > snapshot)].copy()
    active["billing_months"] = _billing_months(active["billing_frequency"])

    elapsed = (snapshot - active["start_date"]).dt.days.astype(float)
    period_days = active["billing_months"] * DAYS_PER_MONTH
    cycles = np.floor(elapsed / period_days) + 1
    active["days_to_renewal"] = cycles * period_days - elapsed

    grouped = active.groupby("account_id")
    features = pd.DataFrame(
        {
            "mrr": grouped["mrr"].sum(),
            "seats": grouped["seats"].sum(),
            "n_subscriptions": grouped.size(),
            "plan_tier": grouped["plan_tier"].agg(_mode),
            "billing_months_mean": grouped["billing_months"].mean(),
            "auto_renew_share": grouped["auto_renew"].mean(),
            "days_to_renewal": grouped["days_to_renewal"].min(),
        }
    )
    if "is_trial" in active:
        features["trial_share"] = grouped["is_trial"].mean()

    past = history.groupby("account_id")
    features["upgrade_count"] = past["upgrade_flag"].sum()
    features["downgrade_count"] = past["downgrade_flag"].sum()

    recent_start = snapshot - pd.Timedelta(days=recent_days)
    recent = history[(history["start_date"] > recent_start) & history["downgrade_flag"]]
    features["recent_downgrade"] = recent.groupby("account_id").size().reindex(features.index).fillna(0).gt(0)
    return features.reset_index()


def _usage_features(usage: pd.DataFrame, subs: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    owner = subs[["subscription_id", "account_id"]].drop_duplicates("subscription_id")
    frame = usage.merge(owner, on="subscription_id", how="inner")
    frame = frame[frame["usage_date"] <= snapshot]

    def window(days: int, offset: int = 0) -> pd.DataFrame:
        upper = snapshot - pd.Timedelta(days=offset)
        lower = upper - pd.Timedelta(days=days)
        return frame[(frame["usage_date"] > lower) & (frame["usage_date"] <= upper)]

    last30 = window(30)
    previous30 = window(30, 30)
    last90 = window(90)

    grouped = last90.groupby("account_id")
    features = pd.DataFrame(
        {
            "usage_90d": grouped["usage_count"].sum(),
            "n_features": grouped["feature_name"].nunique(),
            "beta_share": grouped["is_beta"].mean(),
        }
    )
    errors = grouped["error_count"].sum()
    features["error_rate"] = (errors / features["usage_90d"]).where(features["usage_90d"] > 0)
    features["usage_30d"] = last30.groupby("account_id")["usage_count"].sum()
    previous = previous30.groupby("account_id")["usage_count"].sum()
    features["previous_30d"] = previous
    return features.reset_index()


def _ticket_features(
    tickets: pd.DataFrame, snapshot: pd.Timestamp, high_priority: list[str]
) -> pd.DataFrame:
    frame = tickets[tickets["submitted_at"] <= snapshot].copy()
    closed_known = frame["closed_at"].notna() & (frame["closed_at"] <= snapshot)

    if "resolution_hours" in frame and frame["resolution_hours"].notna().any():
        resolution = frame["resolution_hours"]
    else:
        resolution = (frame["closed_at"] - frame["submitted_at"]).dt.total_seconds() / 3600
    frame["resolution_hours_known"] = resolution.where(closed_known)

    if "first_response_hours" in frame:
        response = frame["first_response_hours"]
    elif "first_response_minutes" in frame:
        response = frame["first_response_minutes"] / 60
    else:
        response = pd.Series(np.nan, index=frame.index)
    responded = frame["submitted_at"] + pd.to_timedelta(response.fillna(np.inf).clip(upper=1e6), unit="h")
    frame["first_response_known"] = response.where(responded <= snapshot)

    frame["satisfaction_known"] = frame["satisfaction"].where(closed_known)
    frame["is_high_priority"] = frame["priority"].astype("string").str.lower().isin(high_priority)

    grouped = frame.groupby("account_id")
    features = pd.DataFrame(
        {
            "n_tickets": grouped.size(),
            "high_priority_share": grouped["is_high_priority"].mean(),
            "mean_resolution_hours": grouped["resolution_hours_known"].mean(),
            "mean_first_response_hours": grouped["first_response_known"].mean(),
            "mean_satisfaction": grouped["satisfaction_known"].mean(),
            "escalation_count": grouped["escalation"].sum(),
        }
    )
    features["satisfaction_missing"] = features["mean_satisfaction"].isna()
    return features.reset_index()


def build_snapshot(tables: Tables, churn: pd.DataFrame, cfg: Config) -> Snapshot:
    snapshot = cfg.snapshot_date
    window_end = cfg.window_end

    accounts = tables.accounts.merge(
        churn[["account_id", "churned", "churn_date", "usable", "status"]], on="account_id", how="left"
    )
    steps = [("all_accounts", len(accounts))]

    population = accounts[accounts["signup_date"] <= snapshot]
    steps.append(("signed_up_on_or_before_snapshot", len(population)))

    already_churned = population["churned"] & (population["churn_date"] <= snapshot)
    population = population[~already_churned]
    steps.append(("not_churned_on_or_before_snapshot", len(population)))

    population = population[population["usable"]]
    steps.append(("churn_date_available_if_flagged", len(population)))

    sub_features = _subscription_features(
        tables.subscriptions, snapshot, int(cfg.eligibility["recent_window_days"])
    )
    population = population.merge(sub_features, on="account_id", how="left", indicator="_sub")
    if cfg.require_active_subscription:
        population = population[population["_sub"] == "both"]
        steps.append(("active_subscription_at_snapshot", len(population)))
    population = population.drop(columns="_sub")

    population = population.merge(
        _usage_features(tables.feature_usage, tables.subscriptions, snapshot), on="account_id", how="left"
    )
    population = population.merge(
        _ticket_features(tables.support_tickets, snapshot, cfg.high_priority_values),
        on="account_id",
        how="left",
    )

    population = population.copy()
    population["tenure_days"] = (snapshot - population["signup_date"]).dt.days.astype(float)
    population["y"] = (
        population["churned"] & (population["churn_date"] > snapshot) & (population["churn_date"] <= window_end)
    ).astype(int)

    population = _finalise(population, tables)
    waterfall = pd.DataFrame(steps, columns=["step", "accounts"])

    positives = int(population["y"].sum())
    balance = pd.DataFrame(
        {
            "snapshot_date": [snapshot.date()],
            "window_end": [window_end.date()],
            "accounts": [len(population)],
            "churners_in_window": [positives],
            "churn_rate": [positives / len(population) if len(population) else np.nan],
        }
    )
    return Snapshot(population.reset_index(drop=True), waterfall, balance)


def _finalise(population: pd.DataFrame, tables: Tables) -> pd.DataFrame:
    count_columns = ["usage_30d", "usage_90d", "n_features", "n_tickets", "escalation_count", "previous_30d"]
    for col in count_columns:
        population[col] = population[col].fillna(0.0).astype(float)
    population["usage_trend"] = (population["usage_30d"] - population["previous_30d"]) / np.maximum(
        population["previous_30d"], 1.0
    )
    population["no_usage"] = (population["usage_90d"] == 0).astype(float)
    population["satisfaction_missing"] = population["satisfaction_missing"].fillna(True).astype(float)
    population["recent_downgrade"] = population["recent_downgrade"].fillna(False).astype(float)

    if "trial_share" not in population:
        trial = tables.accounts.set_index("account_id").get("is_trial")
        population["trial_share"] = (
            population["account_id"].map(trial.astype(float)) if trial is not None else np.nan
        )

    for col in ("mrr", "seats", "n_subscriptions", "upgrade_count", "downgrade_count"):
        population[col] = population[col].fillna(0.0).astype(float)

    for col in CATEGORICAL:
        population[col] = population[col].astype("object").where(population[col].notna(), "unknown").astype(str)

    numeric = [c for c in GENERAL + SUBSCRIPTION + USAGE + SUPPORT if c not in CATEGORICAL]
    for col in numeric:
        population[col] = pd.to_numeric(population[col], errors="coerce").astype(float)
    return population

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from .config import Config

log = logging.getLogger(__name__)

TRUE_VALUES = {"true", "t", "yes", "y", "1", "1.0"}

SCHEMA: dict[str, dict[str, tuple[tuple[str, ...], bool]]] = {
    "accounts": {
        "account_id": (("account_id",), True),
        "industry": (("industry",), True),
        "country": (("country",), True),
        "signup_date": (("signup_date", "sign_up_date", "created_at", "start_date"), True),
        "referral_source": (("referral_source", "acquisition_channel"), True),
        "is_trial": (("is_trial", "trial"), False),
        "churn_flag": (("churn_flag", "churned", "is_churned"), True),
    },
    "subscriptions": {
        "subscription_id": (("subscription_id",), True),
        "account_id": (("account_id",), True),
        "start_date": (("start_date", "subscription_start"), True),
        "end_date": (("end_date", "subscription_end"), True),
        "plan_tier": (("plan_tier", "plan"), True),
        "seats": (("seats",), True),
        "mrr": (("mrr_amount", "mrr", "monthly_recurring_revenue"), True),
        "is_trial": (("is_trial", "trial"), False),
        "upgrade_flag": (("upgrade_flag", "is_upgrade"), True),
        "downgrade_flag": (("downgrade_flag", "is_downgrade"), True),
        "churn_flag": (("churn_flag", "churned", "is_churned"), False),
        "billing_frequency": (("billing_frequency", "billing_cycle"), True),
        "auto_renew": (("auto_renew_flag", "auto_renew", "auto_renewal"), True),
    },
    "feature_usage": {
        "subscription_id": (("subscription_id",), True),
        "usage_date": (("usage_date", "date"), True),
        "feature_name": (("feature_name", "feature"), True),
        "usage_count": (("usage_count", "count"), True),
        "error_count": (("error_count", "errors"), True),
        "is_beta": (("is_beta_feature", "is_beta", "beta_feature"), True),
    },
    "support_tickets": {
        "account_id": (("account_id",), True),
        "submitted_at": (("submitted_at", "created_at", "opened_at"), True),
        "closed_at": (("closed_at", "resolved_at"), True),
        "resolution_hours": (("resolution_time_hours", "resolution_hours"), False),
        "priority": (("priority",), True),
        "first_response_minutes": (("first_response_time_minutes", "first_response_minutes"), False),
        "first_response_hours": (("first_response_time_hours", "first_response_hours"), False),
        "satisfaction": (("satisfaction_score", "csat", "satisfaction"), True),
        "escalation": (("escalation_flag", "escalated", "is_escalated"), True),
    },
    "churn_events": {
        "account_id": (("account_id",), True),
        "churn_date": (("churn_date", "event_date", "date"), True),
        "is_reactivation": (("is_reactivation", "reactivation_flag", "reactivated"), True),
    },
}

DATE_COLUMNS = {
    "accounts": ["signup_date"],
    "subscriptions": ["start_date", "end_date"],
    "feature_usage": ["usage_date"],
    "support_tickets": ["submitted_at", "closed_at"],
    "churn_events": ["churn_date"],
}

BOOL_COLUMNS = {
    "accounts": ["churn_flag", "is_trial"],
    "subscriptions": ["upgrade_flag", "downgrade_flag", "churn_flag", "auto_renew", "is_trial"],
    "feature_usage": ["is_beta"],
    "support_tickets": ["escalation"],
    "churn_events": ["is_reactivation"],
}

NUMERIC_COLUMNS = {
    "subscriptions": ["seats", "mrr"],
    "feature_usage": ["usage_count", "error_count"],
    "support_tickets": ["resolution_hours", "first_response_minutes", "first_response_hours", "satisfaction"],
}


@dataclass
class Tables:
    accounts: pd.DataFrame
    subscriptions: pd.DataFrame
    feature_usage: pd.DataFrame
    support_tickets: pd.DataFrame
    churn_events: pd.DataFrame

    def items(self):
        return [
            ("accounts", self.accounts),
            ("subscriptions", self.subscriptions),
            ("feature_usage", self.feature_usage),
            ("support_tickets", self.support_tickets),
            ("churn_events", self.churn_events),
        ]


def to_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    numeric = pd.to_numeric(series, errors="coerce")
    if series.notna().any() and numeric.notna().sum() == series.notna().sum():
        return (numeric.fillna(0) != 0).astype(bool)
    text = series.astype("string").str.strip().str.lower()
    return text.isin(TRUE_VALUES).astype(bool)


def to_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_localize(None)
    return parsed


def _standardise(name: str, frame: pd.DataFrame) -> pd.DataFrame:
    lookup = {col.strip().lower(): col for col in frame.columns}
    renamed: dict[str, str] = {}
    missing: list[str] = []
    for logical, (aliases, required) in SCHEMA[name].items():
        found = next((lookup[a] for a in aliases if a in lookup), None)
        if found is None:
            if required:
                missing.append(f"{logical} (expected one of: {', '.join(aliases)})")
            continue
        renamed[found] = logical
    if missing:
        raise ValueError(
            f"Table '{name}' is missing required columns: {'; '.join(missing)}. "
            f"Columns found: {', '.join(map(str, frame.columns))}"
        )
    out = frame[list(renamed)].rename(columns=renamed).copy()

    for col in DATE_COLUMNS.get(name, []):
        if col in out:
            out[col] = to_datetime(out[col])
    for col in BOOL_COLUMNS.get(name, []):
        if col in out:
            out[col] = to_bool(out[col])
    for col in NUMERIC_COLUMNS.get(name, []):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "account_id" in out:
        out["account_id"] = out["account_id"].astype(str)
    if "subscription_id" in out:
        out["subscription_id"] = out["subscription_id"].astype(str)
    return out


def load_tables(cfg: Config) -> Tables:
    frames: dict[str, pd.DataFrame] = {}
    for name, filename in cfg.files.items():
        path = cfg.raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download the five RavenStack CSV files and place them in {cfg.raw_dir}."
            )
        frames[name] = _standardise(name, pd.read_csv(path))
        log.info("Loaded %s: %d rows", name, len(frames[name]))

    tables = Tables(**frames)
    if tables.accounts["account_id"].duplicated().any():
        raise ValueError("accounts.account_id must be unique")
    return tables


def data_end_date(tables: Tables) -> pd.Timestamp:
    candidates = [
        tables.churn_events["churn_date"].max(),
        tables.feature_usage["usage_date"].max(),
        tables.support_tickets["submitted_at"].max(),
        tables.support_tickets["closed_at"].max(),
        tables.subscriptions["start_date"].max(),
        tables.subscriptions["end_date"].max(),
    ]
    return max(c for c in candidates if pd.notna(c))


def data_audit(tables: Tables) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for name, frame in tables.items():
        row = {
            "table": name,
            "rows": len(frame),
            "duplicate_rows": int(frame.duplicated().sum()),
            "columns": len(frame.columns),
        }
        for key in ("account_id", "subscription_id"):
            if key in frame:
                row[f"unique_{key}"] = int(frame[key].nunique())
        rows.append(row)
    audit = pd.DataFrame(rows)

    accounts = set(tables.accounts["account_id"])
    subs = tables.subscriptions
    sub_ids = set(subs["subscription_id"])
    checks = {
        "subscriptions_without_account": int((~subs["account_id"].isin(accounts)).sum()),
        "tickets_without_account": int((~tables.support_tickets["account_id"].isin(accounts)).sum()),
        "events_without_account": int((~tables.churn_events["account_id"].isin(accounts)).sum()),
        "usage_without_subscription": int((~tables.feature_usage["subscription_id"].isin(sub_ids)).sum()),
        "subscriptions_end_before_start": int((subs["end_date"] < subs["start_date"]).sum()),
        "tickets_closed_before_submitted": int(
            (tables.support_tickets["closed_at"] < tables.support_tickets["submitted_at"]).sum()
        ),
        "unparsed_dates_accounts_signup": int(tables.accounts["signup_date"].isna().sum()),
    }
    audit_checks = pd.DataFrame({"check": list(checks), "count": list(checks.values())})
    return audit, audit_checks

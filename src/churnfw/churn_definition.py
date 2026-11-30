from __future__ import annotations

import numpy as np
import pandas as pd

from .loader import Tables, data_end_date

STATUS_ORDER = ["flag_with_event", "flag_without_event", "event_without_flag", "no_churn_evidence"]


def account_churn(tables: Tables, definition: str) -> pd.DataFrame:
    accounts = tables.accounts[["account_id", "churn_flag"]].rename(columns={"churn_flag": "flag"})

    events = tables.churn_events
    real = events[~events["is_reactivation"]]
    tau = real.groupby("account_id")["churn_date"].max().rename("last_event_date")
    counts = pd.DataFrame(
        {
            "n_events": events.groupby("account_id").size(),
            "n_real_events": real.groupby("account_id").size(),
        }
    )

    subs = tables.subscriptions
    sub_flag = subs["churn_flag"] if "churn_flag" in subs else subs["end_date"].notna()
    cancelled = subs.assign(cancelled=sub_flag).groupby("account_id")["cancelled"].sum().rename("n_cancelled_subs")
    n_subs = subs.groupby("account_id").size().rename("n_subs")
    data_end = data_end_date(tables)
    ended = subs.assign(ended=subs["end_date"].notna() & (subs["end_date"] <= data_end))
    all_ended = ended.groupby("account_id")["ended"].all().rename("all_subs_ended")
    last_end = subs.groupby("account_id")["end_date"].max().rename("last_subscription_end")

    frame = (
        accounts.merge(tau, on="account_id", how="left")
        .merge(counts, on="account_id", how="left")
        .merge(n_subs, on="account_id", how="left")
        .merge(cancelled, on="account_id", how="left")
        .merge(all_ended, on="account_id", how="left")
        .merge(last_end, on="account_id", how="left")
    )
    for col in ("n_events", "n_real_events", "n_subs", "n_cancelled_subs"):
        frame[col] = frame[col].fillna(0).astype(int)
    frame["all_subs_ended"] = frame["all_subs_ended"].fillna(False).astype(bool)

    has_event = frame["last_event_date"].notna()
    frame["status"] = np.select(
        [frame["flag"] & has_event, frame["flag"] & ~has_event, ~frame["flag"] & has_event],
        STATUS_ORDER[:3],
        default=STATUS_ORDER[3],
    )

    if definition == "flag_and_event":
        frame["churned"] = frame["flag"] & has_event
        frame["churn_date"] = frame["last_event_date"].where(frame["churned"])
        frame["usable"] = ~(frame["flag"] & ~has_event)
    elif definition == "flag_or_all_subscriptions_ended":
        frame["churned"] = frame["flag"] | frame["all_subs_ended"]
        fallback = frame["last_event_date"].fillna(frame["last_subscription_end"])
        frame["churn_date"] = fallback.where(frame["churned"])
        frame["usable"] = ~(frame["churned"] & frame["churn_date"].isna())
    else:
        raise ValueError(f"Unknown churn definition: {definition}")
    return frame


def reconciliation_table(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame["status"].value_counts().reindex(STATUS_ORDER, fill_value=0)
    table = counts.rename_axis("status").reset_index(name="accounts")
    table["share"] = table["accounts"] / table["accounts"].sum()
    totals = pd.DataFrame(
        {
            "status": [
                "accounts_with_churn_flag",
                "accounts_with_any_churn_event",
                "accounts_with_cancelled_subscription",
                "accounts_with_all_subscriptions_ended",
                "accounts_churned_under_definition",
                "accounts_excluded_undated",
            ],
            "accounts": [
                int(frame["flag"].sum()),
                int((frame["n_events"] > 0).sum()),
                int((frame["n_cancelled_subs"] > 0).sum()),
                int(frame["all_subs_ended"].sum()),
                int(frame["churned"].sum()),
                int((~frame["usable"]).sum()),
            ],
        }
    )
    totals["share"] = totals["accounts"] / len(frame)
    return pd.concat([table, totals], ignore_index=True)

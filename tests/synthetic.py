from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_END = pd.Timestamp("2024-12-31")
FILES = {
    "accounts": "ravenstack_accounts.csv",
    "subscriptions": "ravenstack_subscriptions.csv",
    "feature_usage": "ravenstack_feature_usage.csv",
    "support_tickets": "ravenstack_support_tickets.csv",
    "churn_events": "ravenstack_churn_events.csv",
}


def _dates(rng: np.random.Generator, start: pd.Timestamp, end: pd.Timestamp, size: int) -> pd.DatetimeIndex:
    span = (end - start).days
    return start + pd.to_timedelta(rng.integers(0, max(span, 1), size=size), unit="D")


def make_dataset(directory: Path, n_accounts: int = 400, seed: int = 11) -> None:
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)
    ids = [f"A-{i:04d}" for i in range(n_accounts)]

    signup = _dates(rng, pd.Timestamp("2023-01-01"), pd.Timestamp("2024-03-31"), n_accounts)
    engagement = rng.normal(0, 1, n_accounts)
    support_issues = rng.normal(0, 1, n_accounts)
    propensity = -0.9 - 1.1 * engagement + 0.8 * support_issues
    churn_probability = 1 / (1 + np.exp(-propensity))
    flagged = rng.random(n_accounts) < np.clip(churn_probability * 1.2, 0, 0.9)
    churn_date = _dates(rng, pd.Timestamp("2023-06-01"), DATA_END, n_accounts)
    churn_date = pd.DatetimeIndex(np.maximum(churn_date.values, (signup + pd.Timedelta(days=120)).values))

    accounts = pd.DataFrame(
        {
            "account_id": ids,
            "account_name": [f"Company {i}" for i in range(n_accounts)],
            "industry": rng.choice(["DevTools", "FinTech", "HealthTech", "EdTech", "Cybersecurity"], n_accounts),
            "country": rng.choice(["US", "UK", "DE", "IN", "FR"], n_accounts),
            "signup_date": signup.strftime("%Y-%m-%d"),
            "referral_source": rng.choice(["organic", "ads", "partner", "event", "other"], n_accounts),
            "plan_tier": rng.choice(["Basic", "Pro", "Enterprise"], n_accounts),
            "seats": rng.integers(2, 80, n_accounts),
            "is_trial": rng.random(n_accounts) < 0.1,
            "churn_flag": flagged,
        }
    )

    sub_rows = []
    sub_counter = 0
    for i, account in enumerate(ids):
        for _ in range(int(rng.integers(2, 6))):
            start = signup[i] + pd.Timedelta(days=int(rng.integers(0, 90)))
            end = pd.NaT
            if flagged[i]:
                end = churn_date[i]
            elif rng.random() < 0.15:
                end = start + pd.Timedelta(days=int(rng.integers(60, 300)))
                if end > DATA_END:
                    end = pd.NaT
            if pd.notna(end) and end <= start:
                end = start + pd.Timedelta(days=30)
            sub_rows.append(
                {
                    "subscription_id": f"S-{sub_counter:05d}",
                    "account_id": account,
                    "start_date": start,
                    "end_date": end,
                    "plan_tier": rng.choice(["Basic", "Pro", "Enterprise"]),
                    "seats": int(rng.integers(2, 40)),
                    "mrr_amount": float(np.round(rng.gamma(3.0, 250.0), 2)),
                    "is_trial": bool(rng.random() < 0.05),
                    "upgrade_flag": bool(rng.random() < 0.12),
                    "downgrade_flag": bool(rng.random() < 0.10 + 0.05 * (support_issues[i] > 1)),
                    "churn_flag": bool(pd.notna(end)),
                    "billing_frequency": rng.choice(["monthly", "annual"], p=[0.7, 0.3]),
                    "auto_renew_flag": bool(rng.random() < 0.7),
                }
            )
            sub_counter += 1
    subscriptions = pd.DataFrame(sub_rows)
    subscriptions["arr_amount"] = subscriptions["mrr_amount"] * 12

    owner_index = {a: i for i, a in enumerate(ids)}
    usage_rows = []
    features = ["dashboard", "api", "reports", "alerts", "export", "sso"]
    for sub in subscriptions.itertuples():
        i = owner_index[sub.account_id]
        stop = min(sub.end_date if pd.notna(sub.end_date) else DATA_END, DATA_END)
        count = int(rng.integers(6, 14))
        when = _dates(rng, sub.start_date, stop, count)
        rate = np.exp(2.0 + 0.5 * engagement[i])
        for day in when:
            fading = 1.0
            if flagged[i] and (churn_date[i] - day).days < 75:
                fading = 0.35
            usage_rows.append(
                {
                    "usage_id": f"U-{len(usage_rows):06d}",
                    "subscription_id": sub.subscription_id,
                    "usage_date": day,
                    "feature_name": features[int(rng.integers(0, len(features)))],
                    "usage_count": int(rng.poisson(rate * fading)),
                    "usage_duration_secs": int(rng.integers(30, 4000)),
                    "error_count": int(rng.poisson(0.4 + 0.3 * support_issues[i] ** 2 / 2)),
                    "is_beta_feature": bool(rng.random() < 0.1),
                }
            )
    usage = pd.DataFrame(usage_rows)

    ticket_rows = []
    for i, account in enumerate(ids):
        for _ in range(int(rng.poisson(3 + 1.5 * max(support_issues[i], 0)))):
            submitted = _dates(rng, signup[i], DATA_END, 1)[0]
            resolution = float(rng.gamma(2.0, 12.0))
            ticket_rows.append(
                {
                    "ticket_id": f"T-{len(ticket_rows):05d}",
                    "account_id": account,
                    "submitted_at": submitted,
                    "closed_at": submitted + pd.Timedelta(hours=resolution),
                    "resolution_time_hours": resolution,
                    "priority": rng.choice(["low", "medium", "high", "urgent"], p=[0.3, 0.4, 0.2, 0.1]),
                    "first_response_time_minutes": float(rng.gamma(2.0, 40.0)),
                    "satisfaction_score": float(rng.integers(1, 6)) if rng.random() < 0.6 else np.nan,
                    "escalation_flag": bool(rng.random() < 0.05 + 0.08 * (support_issues[i] > 0.8)),
                }
            )
    tickets = pd.DataFrame(ticket_rows)

    event_rows = []
    for i, account in enumerate(ids):
        if flagged[i] and rng.random() > 0.06:
            event_rows.append(
                {
                    "churn_event_id": f"E-{len(event_rows):05d}",
                    "account_id": account,
                    "churn_date": churn_date[i],
                    "reason_code": rng.choice(["pricing", "features", "support", "competitor"]),
                    "refund_amount_usd": float(rng.choice([0, 0, 50, 200])),
                    "preceding_upgrade_flag": False,
                    "preceding_downgrade_flag": bool(rng.random() < 0.2),
                    "is_reactivation": False,
                    "feedback_text": "",
                }
            )
        elif not flagged[i] and rng.random() < 0.08:
            early = signup[i] + pd.Timedelta(days=150)
            event_rows.append(
                {
                    "churn_event_id": f"E-{len(event_rows):05d}",
                    "account_id": account,
                    "churn_date": early,
                    "reason_code": "pricing",
                    "refund_amount_usd": 0.0,
                    "preceding_upgrade_flag": False,
                    "preceding_downgrade_flag": False,
                    "is_reactivation": False,
                    "feedback_text": "",
                }
            )
            event_rows.append(
                {
                    "churn_event_id": f"E-{len(event_rows):05d}",
                    "account_id": account,
                    "churn_date": early + pd.Timedelta(days=45),
                    "reason_code": "",
                    "refund_amount_usd": 0.0,
                    "preceding_upgrade_flag": False,
                    "preceding_downgrade_flag": False,
                    "is_reactivation": True,
                    "feedback_text": "",
                }
            )
    events = pd.DataFrame(event_rows)

    frames = {
        "accounts": accounts,
        "subscriptions": subscriptions,
        "feature_usage": usage,
        "support_tickets": tickets,
        "churn_events": events,
    }
    for name, frame in frames.items():
        frame.to_csv(directory / FILES[name], index=False)

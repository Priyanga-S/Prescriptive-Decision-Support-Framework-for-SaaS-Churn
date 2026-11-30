from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix



@contextmanager
def _silence_solver_output():
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        os.dup2(saved, 1)
        os.close(devnull)
        os.close(saved)


def _empty(pairs: pd.DataFrame) -> pd.DataFrame:
    return pairs.iloc[0:0].copy()


def exact_selection(pairs: pd.DataFrame, budget: float) -> pd.DataFrame:
    candidates = pairs[pairs["net"] > 0].reset_index(drop=True)
    if candidates.empty or budget <= 0:
        return _empty(pairs)

    count = len(candidates)
    account_codes = pd.factorize(candidates["account_id"])[0]
    one_per_account = csr_matrix((np.ones(count), (account_codes, np.arange(count))))
    budget_row = csr_matrix(candidates["cost"].to_numpy().reshape(1, -1))

    with _silence_solver_output():
        result = milp(
            c=-candidates["net"].to_numpy(),
            constraints=[
                LinearConstraint(one_per_account, -np.inf, 1.0),
                LinearConstraint(budget_row, -np.inf, budget),
            ],
            integrality=np.ones(count),
            bounds=Bounds(0, 1),
            options={"mip_rel_gap": 1e-9},
        )
    if not result.success or result.x is None:
        raise RuntimeError(f"Integer programme failed: {result.message}")
    chosen = result.x.round().astype(bool)
    return candidates[chosen].reset_index(drop=True)


def greedy_selection(pairs: pd.DataFrame, budget: float) -> pd.DataFrame:
    candidates = pairs[pairs["net"] > 0].copy()
    if candidates.empty or budget <= 0:
        return _empty(pairs)
    candidates["ratio"] = candidates["net"] / candidates["cost"]
    candidates = candidates.sort_values(["ratio", "account_id"], ascending=[False, True], kind="stable")

    spent = 0.0
    used: set[str] = set()
    keep: list[int] = []
    for index, account, cost in zip(candidates.index, candidates["account_id"], candidates["cost"]):
        if account in used or spent + cost > budget:
            continue
        keep.append(index)
        used.add(account)
        spent += cost
    return candidates.loc[keep].drop(columns="ratio").reset_index(drop=True)


def timed(method, pairs: pd.DataFrame, budget: float) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    selection = method(pairs, budget)
    return selection, time.perf_counter() - start


def ranking_selection(standard: pd.DataFrame, budget: float, key: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-key, kind="stable")
    spent = 0.0
    keep: list[int] = []
    costs = standard["cost"].to_numpy()
    for position in order:
        cost = costs[position]
        if spent + cost > budget:
            continue
        keep.append(position)
        spent += cost
    return standard.iloc[keep].reset_index(drop=True)


def prediction_only_selection(standard: pd.DataFrame, budget: float) -> pd.DataFrame:
    return ranking_selection(standard, budget, standard["p"].to_numpy())


def value_weighted_selection(standard: pd.DataFrame, budget: float) -> pd.DataFrame:
    return ranking_selection(standard, budget, (standard["p"] * standard["value"]).to_numpy())


def selection_checks(selection: pd.DataFrame, budget: float, one_per_account: bool = True) -> None:
    if selection["cost"].sum() > budget + 1e-6:
        raise AssertionError("Selection exceeds the budget")
    if one_per_account and selection["account_id"].duplicated().any():
        raise AssertionError("An account received more than one action")

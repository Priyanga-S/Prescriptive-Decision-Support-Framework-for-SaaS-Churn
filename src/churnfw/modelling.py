from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import Config
from .features import FEATURE_CONFIGS, categorical_in, config_columns, numeric_in

log = logging.getLogger(__name__)

METRICS = ["pr_auc", "roc_auc", "recall_at_fraction", "brier"]
HIGHER_IS_BETTER = {"pr_auc": True, "roc_auc": True, "recall_at_fraction": True, "brier": False}


def recall_at_fraction(y: np.ndarray, p: np.ndarray, fraction: float) -> float:
    positives = y.sum()
    if positives == 0:
        return float("nan")
    k = max(1, int(np.ceil(fraction * len(y))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / positives)


def fold_metrics(y: np.ndarray, p: np.ndarray, fraction: float) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall_at_fraction": recall_at_fraction(y, p, fraction),
        "brier": float(brier_score_loss(y, p)),
    }


def _estimator(name: str, cfg: Config):
    pred = cfg.prediction
    weight = pred["class_weight"]
    seed = cfg.seed
    if name == "logistic_regression":
        params = pred["logistic_regression"]
        return LogisticRegression(
            C=params["C"], max_iter=params["max_iter"], class_weight=weight, random_state=seed
        )
    if name == "random_forest":
        params = pred["random_forest"]
        rf_weight = "balanced_subsample" if weight == "balanced" else weight
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight=rf_weight,
            n_jobs=1,
            random_state=seed,
        )
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(class_weight=weight, random_state=seed)
    raise ValueError(f"Unknown model: {name}")


def _preprocessor(columns: list[str]) -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore", min_frequency=0.02)
    return ColumnTransformer(
        [("num", numeric, numeric_in(columns)), ("cat", categorical, categorical_in(columns))],
        sparse_threshold=0.0,
    )


def build_pipeline(model: str, columns: list[str], cfg: Config, calibrate: bool | None = None) -> Pipeline:
    pred = cfg.prediction
    estimator = _estimator(model, cfg)
    use_calibration = pred["calibrate"] if calibrate is None else calibrate
    if use_calibration:
        estimator = CalibratedClassifierCV(
            estimator, method=pred["calibration_method"], cv=int(pred["calibration_cv"])
        )
    return Pipeline([("prepare", _preprocessor(columns)), ("model", estimator)])


def _fit_fold(pipeline, X, y, train, test):
    fitted = clone(pipeline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted.fit(X.iloc[train], y[train])
        return fitted.predict_proba(X.iloc[test])[:, 1]


@dataclass
class PredictionResults:
    fold_metrics: pd.DataFrame
    oof: dict[tuple[str, str], np.ndarray]
    summary: pd.DataFrame
    paired: pd.DataFrame
    selected_config: str
    selected_model: str
    n_splits: int
    n_repeats: int


def make_splits(y: np.ndarray, cfg: Config) -> list[tuple[np.ndarray, np.ndarray]]:
    n_splits = int(cfg.prediction["n_splits"])
    positives = int(y.sum())
    if positives < n_splits:
        raise ValueError(
            f"Only {positives} churners in the label window; at least {n_splits} are needed for "
            f"{n_splits}-fold stratified validation. Choose an earlier snapshot date."
        )
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=int(cfg.prediction["n_repeats"]), random_state=cfg.seed
    )
    splits = list(splitter.split(np.zeros(len(y)), y))
    needed = int(cfg.prediction["calibration_cv"]) if cfg.prediction["calibrate"] else 0
    smallest = min(int(y[train].sum()) for train, _ in splits)
    if smallest < needed:
        raise ValueError(
            f"A training fold has only {smallest} churners, fewer than the {needed} required for "
            "calibration. Use an earlier snapshot date or set prediction.calibrate to false."
        )
    return splits


def evaluate_models(
    population: pd.DataFrame, cfg: Config, models: list[str], configs: list[str] | None = None
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    y = population["y"].to_numpy()
    splits = make_splits(y, cfg)
    n_splits = int(cfg.prediction["n_splits"])
    n_repeats = int(cfg.prediction["n_repeats"])
    fraction = float(cfg.prediction["recall_fraction"])
    rows: list[dict] = []
    oof: dict[tuple[str, str], np.ndarray] = {}

    for config_name in configs or list(FEATURE_CONFIGS):
        columns = config_columns(config_name)
        X = population[columns]
        for model in models:
            pipeline = build_pipeline(model, columns, cfg)
            log.info("Validating %s / %s", config_name, model)
            predictions = Parallel(n_jobs=cfg.n_jobs)(
                delayed(_fit_fold)(pipeline, X, y, train, test) for train, test in splits
            )
            store = np.full((n_repeats, len(y)), np.nan)
            for index, ((_, test), p) in enumerate(zip(splits, predictions)):
                store[index // n_splits, test] = p
                rows.append(
                    {
                        "config": config_name,
                        "model": model,
                        "fold": index,
                        "repeat": index // n_splits,
                        **fold_metrics(y[test], p, fraction),
                    }
                )
            if np.isnan(store).any():
                raise RuntimeError("Out-of-fold predictions are incomplete")
            oof[(config_name, model)] = store
    return pd.DataFrame(rows), oof


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    grouped = folds.groupby(["config", "model"])[METRICS]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std().add_suffix("_sd")
    return pd.concat([mean, std], axis=1).reset_index()


def paired_differences(folds: pd.DataFrame, reference: str = "i_general") -> pd.DataFrame:
    rows = []
    for model, model_folds in folds.groupby("model"):
        base = model_folds[model_folds["config"] == reference].set_index("fold")
        if base.empty:
            continue
        for config, config_folds in model_folds.groupby("config"):
            if config == reference:
                continue
            current = config_folds.set_index("fold")
            for metric in METRICS:
                diff = (current[metric] - base[metric]).dropna()
                improved = diff > 0 if HIGHER_IS_BETTER[metric] else diff < 0
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        p_value = float(wilcoxon(diff).pvalue) if (diff != 0).any() else float("nan")
                except ValueError:
                    p_value = float("nan")
                rows.append(
                    {
                        "model": model,
                        "config": config,
                        "reference": reference,
                        "metric": metric,
                        "mean_difference": float(diff.mean()),
                        "sd_difference": float(diff.std()),
                        "share_of_folds_better": float(improved.mean()),
                        "wilcoxon_p_descriptive": p_value,
                    }
                )
    return pd.DataFrame(rows)


def select_model(summary: pd.DataFrame, cfg: Config) -> tuple[str, str]:
    config_name = cfg.prediction["selected_config"]
    if config_name not in FEATURE_CONFIGS:
        raise ValueError(f"selected_config must be one of {list(FEATURE_CONFIGS)}")
    subset = summary[summary["config"] == config_name]
    forced = cfg.prediction.get("selected_model")
    if forced:
        return config_name, forced
    candidates = subset[subset["model"].isin(["logistic_regression", "random_forest"])]
    best = candidates.sort_values(["pr_auc_mean", "brier_mean"], ascending=[False, True]).iloc[0]
    return config_name, str(best["model"])


def run_prediction(population: pd.DataFrame, cfg: Config) -> PredictionResults:
    models = ["logistic_regression", "random_forest"]
    folds, oof = evaluate_models(population, cfg, models)

    if cfg.prediction.get("gradient_boosting_check"):
        extra_folds, extra_oof = evaluate_models(
            population, cfg, ["gradient_boosting"], [cfg.prediction["selected_config"]]
        )
        folds = pd.concat([folds, extra_folds], ignore_index=True)
        oof.update(extra_oof)

    summary = summarise(folds)
    config_name, model = select_model(summary, cfg)
    return PredictionResults(
        fold_metrics=folds,
        oof=oof,
        summary=summary,
        paired=paired_differences(folds),
        selected_config=config_name,
        selected_model=model,
        n_splits=int(cfg.prediction["n_splits"]),
        n_repeats=int(cfg.prediction["n_repeats"]),
    )


def averaged_oof(results: PredictionResults) -> np.ndarray:
    return results.oof[(results.selected_config, results.selected_model)].mean(axis=0)


def pooled_metrics(y: np.ndarray, p: np.ndarray, fraction: float) -> dict[str, float]:
    return {**fold_metrics(y, p, fraction), "sum_of_probabilities": float(p.sum()), "churners": float(y.sum())}


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int) -> pd.DataFrame:
    frame = pd.DataFrame({"p": p, "y": y})
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), q=bins, labels=False)
    table = frame.groupby("bin").agg(
        accounts=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")
    )
    return table.reset_index()


def feature_importance(population: pd.DataFrame, cfg: Config, config_name: str, model: str) -> pd.DataFrame:
    columns = config_columns(config_name)
    pipeline = build_pipeline(model, columns, cfg, calibrate=False)
    y = population["y"].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipeline.fit(population[columns], y)
    names = pipeline.named_steps["prepare"].get_feature_names_out()
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "coef_"):
        values = estimator.coef_.ravel()
        kind = "standardised_coefficient"
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
        kind = "impurity_importance"
    else:
        return pd.DataFrame(columns=["feature", "value", "kind"])
    table = pd.DataFrame({"feature": names, "value": values, "kind": kind})
    return table.reindex(table["value"].abs().sort_values(ascending=False).index).reset_index(drop=True)

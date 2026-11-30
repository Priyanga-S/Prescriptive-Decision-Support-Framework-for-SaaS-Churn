from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from churnfw.config import load_config
from synthetic import make_dataset

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def dataset_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("raw")
    make_dataset(directory)
    return directory


@pytest.fixture()
def cfg(tmp_path, dataset_dir):
    with open(REPO / "config.yaml", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    raw["paths"]["raw_dir"] = str(dataset_dir)
    raw["paths"]["output_dir"] = str(tmp_path / "outputs")
    raw["prediction"]["n_repeats"] = 2
    raw["prediction"]["random_forest"]["n_estimators"] = 60
    raw["prediction"]["gradient_boosting_check"] = True
    raw["simulation"]["replications"] = 120
    raw["n_jobs"] = 1
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(path)

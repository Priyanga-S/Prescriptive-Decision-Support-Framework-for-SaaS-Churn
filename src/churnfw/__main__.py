from __future__ import annotations

import argparse
import logging
import sys

from .config import CHURN_DEFINITIONS, load_config
from .pipeline import STAGES, run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churnfw", description="Prescriptive churn decision support framework")
    parser.add_argument("stage", choices=["all", *STAGES], help="pipeline stage to run")
    parser.add_argument("--config", default="config.yaml", help="path to the configuration file")
    parser.add_argument("--snapshot", help="snapshot date override (YYYY-MM-DD)")
    parser.add_argument("--churn-definition", choices=CHURN_DEFINITIONS, help="account-level churn definition override")
    parser.add_argument("--output-tag", help="write results to a sub-folder of the output directory")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = load_config(args.config, args.snapshot, args.churn_definition, args.output_tag)
    run(cfg, args.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())

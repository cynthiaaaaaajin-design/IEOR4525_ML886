"""Reproduce a recorded XGBoost candidate from the shared Section 3–4 inputs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys

from xgboost_search import FOLDS, INPUTS, SERVICES, digest, read, write

REPO = Path(__file__).resolve().parent
REPORTS = REPO / "sections_3_4_results/xgboost_tuning"
PARAMETERS = ("max_depth", "learning_rate", "min_child_weight", "subsample",
              "colsample_bytree", "reg_alpha", "reg_lambda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", required=True, choices=SERVICES)
    parser.add_argument("--trial", required=True, type=int)
    parser.add_argument("--split", choices=FOLDS, help="Run one fold. The default replays all five.")
    parser.add_argument("--feature-dir", type=Path, default=Path("features_v2"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    feature_dir = args.feature_dir.resolve()
    config = read(REPORTS / "run_config.json")
    if {name: digest(feature_dir / name) for name in INPUTS} != config["feature_hashes"]:
        parser.error("Use the exact feature export identified by the report's three SHA-256 hashes.")
    with (REPORTS / "trials.csv").open(newline="") as handle:
        candidate = next((row for row in csv.DictReader(handle)
                          if row["service"] == args.service and int(row["trial"]) == args.trial), None)
    if candidate is None:
        parser.error("No recorded candidate matches this service and trial number.")
    params = {name: float(candidate[name]) for name in PARAMETERS}
    params["max_depth"] = int(params["max_depth"])
    out = args.output_dir.resolve()
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error("Use a new output directory to preserve existing results.")
    write(out / "job.json", {"service": args.service, "trial": args.trial,
                            "threads": config["hardware"]["training_threads"], "params": params,
                            "folds": [args.split] if args.split else list(FOLDS)})
    subprocess.run([sys.executable, str(REPO / "xgboost_search.py"), "worker",
                    "--features", str(feature_dir), "--folder", str(out)], check=True)


if __name__ == "__main__":
    main()

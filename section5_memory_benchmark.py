"""Measure peak process RSS for the existing Section 5 fitting-row experiment."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from baseline_models import split_frames
from section5_training_experiments import (
    BASELINE_PARAMS, MODEL, SPLITS, load_common_rows, sample_variants,
)
from tree_models import encode

SEED = 42
SERVICES = ("yellow", "fhvhv")
TARGET_COLUMN = "__benchmark_target"


def measure_fit(path: Path) -> None:
    from xgboost import XGBRegressor, __version__ as xgb_version

    train = pd.read_pickle(path)
    target = train.pop(TARGET_COLUMN)
    XGBRegressor(**BASELINE_PARAMS[MODEL]).fit(train, target)
    # macOS reports bytes, while Linux reports KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 2**20 if sys.platform == "darwin" else 2**10
    print(json.dumps({"peak_rss_mib": rss / divisor, "xgboost_version": xgb_version}))


def benchmark(feature_dir: Path, output: Path) -> None:
    rows = []
    with TemporaryDirectory(prefix="section5-memory-") as tmp:
        encoded_path = Path(tmp) / "train.pkl"
        for service in SERVICES:
            frame, target, columns = load_common_rows(
                feature_dir, service, max(split.eval_end for split in SPLITS.values())
            )
            base_key = f"{service}_base"
            for split in SPLITS.values():
                full_train, _ = split_frames(frame, split)
                months = pd.Timestamp(split.train_end).month - 1
                for _, _, _, train, metadata in sample_variants(full_train, base_key, months):
                    if metadata["sample_seed"] not in (None, SEED):
                        break
                    train_x, _ = encode(train, train.iloc[:0], columns[base_key], MODEL)
                    train_x[TARGET_COLUMN] = train[target]
                    train_x.to_pickle(encoded_path)
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--worker", str(encoded_path)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    row = {
                        "service": service,
                        "split": split.name,
                        **metadata,
                        "train_rows": len(train),
                        **json.loads(result.stdout),
                        "platform": f"{platform.system()} {platform.machine()}",
                    }
                    rows.append(row)
                    print(row, flush=True)
            del frame
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False, mode="x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, default=Path("features_v2"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        measure_fit(args.worker)
    elif args.output:
        benchmark(args.feature_dir, args.output)
    else:
        parser.error("--output is required")


if __name__ == "__main__":
    main()

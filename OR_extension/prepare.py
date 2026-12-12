"""Extend the team feature pipeline through 2024 for Yellow Taxi only."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_cell(notebook, starts_with):
    cells = read_json(notebook)["cells"]
    matches = [
        "".join(cell["source"]) for cell in cells
        if cell["cell_type"] == "code" and "".join(cell["source"]).startswith(starts_with)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {starts_with!r} cell in {notebook.name}.")
    return matches[0]


def run_cell(notebook, starts_with, scope, before=None):
    code = source_cell(notebook, starts_with)
    if before:
        code, marker, _ = code.partition(before)
        if not marker:
            raise ValueError(f"Notebook cell boundary changed: {before!r}")
    exec(compile(code, f"{notebook.name}:{starts_with}", "exec"), scope)


def reuse_seed(previous_data, scope):
    import pandas as pd

    previous = read_json(previous_data / "data_prep_manifest.json")
    data = scope["DATA_DIR"]
    for name in ("zones.csv", "zone_neighbors.csv"):
        shutil.copyfile(previous_data / name, data / name)
    scope["zones"] = pd.read_csv(data / "zones.csv")
    scope["zone_sources"] = previous["zone_sources"]

    old_weather = {
        entry["url"]: entry for entry in previous["weather"]["sources"]
    }
    fresh_download = scope["download"]

    def download(url, destination, retries=3):
        entry = old_weather.get(url)
        if entry is not None:
            source = previous_data / "raw" / Path(destination).name
            if sha256(source) != entry["sha256"]:
                raise ValueError(f"Existing weather data does not match manifest: {source.name}")
            shutil.copyfile(source, destination)
            return entry
        return fresh_download(url, destination, retries)

    scope["download"] = download
    return {
        entry["month"]: entry for entry in previous["monthly"] if entry["service"] == "yellow"
    }


def prepare(previous_data, output):
    prep = REPO / "01_data_preparation.ipynb"
    features = REPO / "02_feature_engineering.ipynb"
    data = output / "nyc_taxi_data_v2"
    monthly = data / "monthly"
    scope = {
        "Path": Path, "PROJECT_DIR": REPO, "DATA_DIR": data, "RAW_DIR": data / "raw", "MONTHLY_DIR": monthly,
        "STUDY_START_MONTH": "2023-01", "END_MONTH": "2024-12", "HISTORY_START_MONTH": "2022-12",
        "SERVICES": ["yellow"], "KEEP_RAW_FILES": False, "MAX_TRIP_MINUTES": 180,
        "NOAA_STATION": "72505394728", "LOCAL_TIMEZONE": "America/New_York",
        "OUTPUT_DIR": output / "features_v2", "WARMUP_HOURS": 672, "WEATHER_LAG_HOURS": 1,
        "display": lambda frame: print(frame.to_string()),
    }
    run_cell(prep, "import hashlib", scope)
    scope["con"].execute("SET memory_limit='2GB'")
    scope["con"].execute("SET threads=4")
    if previous_data is None:
        run_cell(prep, "import shapefile", scope)
        old_months = {}
    else:
        old_months = reuse_seed(previous_data, scope)

    run_cell(prep, "def aggregation_sql", scope, before="\nmonthly_manifest = []")
    month_entries = []
    for month in scope["MONTHS"]:
        if month in old_months:
            entry = old_months[month]
            name = f"yellow_{month}.parquet"
            source = previous_data / "monthly" / name
            if sha256(source) != entry["aggregate_sha256"]:
                raise ValueError(f"Existing trip aggregate does not match manifest: {name}")
            shutil.copyfile(source, monthly / name)
            print(f"Verified and reused Yellow {month}", flush=True)
        else:
            print(f"Preparing Yellow {month}", flush=True)
            entry = scope["process_month"]("yellow", month)
        month_entries.append(entry)
    scope["monthly_manifest"] = month_entries

    run_cell(prep, "monthly_files = ", scope)
    run_cell(prep, "weather_frames=", scope)
    run_cell(prep, "panel=pq.read_table", scope)
    scope["con"].close()
    del scope["panel"]

    sys.path.insert(0, str(REPO))
    run_cell(features, "import os", scope)
    run_cell(features, "WEATHER_COLS", scope)
    run_cell(features, "def spot_check", scope)
    run_cell(features, "if features.isna()", scope)
    run_cell(features, "import sys", scope)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-data", type=Path,
                        help="Optional verified 2023 preparation cache. Omit to use public sources.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.previous_data.resolve() if args.previous_data else None, args.output.resolve())

"""Extract shared validation files, replay frozen tuned RF, and write a manifest.

Run in the analysis environment; all generated predictions remain under results/.
No final-test fitting or parameter search is performed.
"""
import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

from section5_evaluation import ROOT, SERVICES, SPLITS, MODELS, source_model


def prepare(inputs, rf_root, manifest, replay=False, jobs=4):
    inputs, rf_root, manifest = Path(inputs).resolve(), Path(rf_root).resolve(), Path(manifest).resolve()
    if replay:
        inputs.mkdir(parents=True, exist_ok=True)
        for archive in (ROOT / "section5_validation_handoff").glob("*.zip"):
            with ZipFile(archive) as z:
                z.extractall(inputs)
        from replay_rf_trial import replay as replay_rf
        for service in SERVICES:
            for split in SPLITS:
                out = rf_root / service / split
                replay_rf(service, out, inputs / "features_v2", split_name=split, n_jobs=jobs)
    entries = []
    for service in SERVICES:
        for split in SPLITS:
            for model in MODELS:
                source = source_model(service, model)
                if model == "random_forest":
                    # Also accept one complete per-service replay folder.
                    candidates = [rf_root / service / split / service / split / f"{source}_predictions.parquet",
                                  rf_root / service / service / split / f"{source}_predictions.parquet"]
                    path = next((p for p in candidates if p.exists()), candidates[0])
                else:
                    folder = "baselines" if model in MODELS[:2] else ("lasso" if model == "lasso" else "xgboost_tuning")
                    path = inputs / folder / service / split / f"{source}_predictions.parquet"
                if not path.is_file():
                    raise FileNotFoundError(path)
                entries.append(dict(service=service, split=split, model=model, source_model=source,
                                    path=os.path.relpath(path, manifest.parent)))
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(dict(services=list(SERVICES), predictions=entries), indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "results/section5_inputs")
    parser.add_argument("--rf-root", type=Path, default=ROOT / "results/section5_rf_replay")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/section5_inputs/complete_manifest.json")
    parser.add_argument("--replay-rf", action="store_true", help="Extract archives and refit 10 frozen validation forests; use a new rf-root")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    print(prepare(args.inputs, args.rf_root, args.manifest, args.replay_rf, args.jobs))

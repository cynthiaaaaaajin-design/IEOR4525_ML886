"""Build a section-organized hand-in without changing runnable source paths.

The archive includes a hash-checked workspace restorer. No training is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def destination(path):
    name = path.name
    s = path.as_posix()
    if s.startswith('submission_review/'):
        return Path('review') / path.relative_to('submission_review')
    if s.startswith('section2_results/'):
        return Path('sec2_linear_models/results') / path.relative_to('section2_results')
    if name in ('baseline_models.py', 'lasso_models.py'):
        return Path('sec2_linear_models/code') / name
    if name.startswith(('03_', '04_', '05_')) and path.suffix == '.ipynb':
        return Path('sec2_linear_models/notebooks') / name
    if name.startswith(('01_', '02_')) and path.suffix == '.ipynb':
        return Path('sec1_data_features/notebooks') / name
    if name.startswith('09_') and path.suffix == '.ipynb':
        return Path('sec3_random_forest/notebooks') / name
    if name in ('rf_search_fast.py', 'replay_rf_trial.py'):
        return Path('sec3_random_forest/code') / name
    if s.startswith('sections_3_4_results/random_forest_tuning/'):
        return Path('sec3_random_forest/results/random_forest_tuning') / path.relative_to('sections_3_4_results/random_forest_tuning')
    if s.startswith('OR_extension/'):
        relative = path.relative_to('OR_extension')
        if relative.parts[0] == 'summary_tables':
            return Path('sec6_or_extension/results') / Path(*relative.parts[1:])
        return Path('sec6_or_extension/code' if path.suffix == '.py' else 'sec6_or_extension') / relative
    if s.startswith('sections_3_4_results/untuned/'):
        return Path('shared/untuned_tree_results') / path.relative_to('sections_3_4_results/untuned')
    if name == '06_random_forest_and_xgboost_untuned.ipynb':
        return Path('shared/notebooks') / name
    if s.startswith('sections_3_4_results/'):
        return Path('sec4_xgboost/results') / path.relative_to('sections_3_4_results')
    if name.startswith(('06_', '07_')) and path.suffix == '.ipynb':
        return Path('sec4_xgboost/notebooks') / name
    if name in ('xgboost_search.py', 'replay_xgb_trial.py'):
        return Path('sec4_xgboost/code') / name
    if name == '08_section5_model_comparison.ipynb':
        return Path('sec5_evaluation/Yuetong_Lin_comparison/notebooks') / name
    if name in ('section5_evaluation.py', 'section5_final_summary.py', 'prepare_section5_predictions.py'):
        return Path('sec5_evaluation/Yuetong_Lin_comparison/code') / name
    if s.startswith('section5/'):
        return Path('sec5_evaluation/Yuetong_Lin_comparison/documentation') / path.relative_to('section5')
    if s.startswith('section5_results/'):
        relative = path.relative_to('section5_results')
        is_a = relative.parts[0].startswith(('evaluation_', 'published_', 'xgboost_variants')) or relative.as_posix() == 'run_config.json'
        return Path('sec5_evaluation/Yuetong_Lin_comparison/results' if is_a else 'sec5_evaluation/Xin_Yu_experiments/results') / relative
    if name == '08_section5_training_experiments.ipynb':
        return Path('sec5_evaluation/Xin_Yu_experiments/notebooks') / name
    if name in ('section5_training_experiments.py', 'section5_final_evaluation.py', 'section5_memory_benchmark.py'):
        return Path('sec5_evaluation/Xin_Yu_experiments/code') / name
    if s.startswith('section5_validation_handoff/'):
        return Path('shared/validation_handoff') / path.relative_to('section5_validation_handoff')
    if s.startswith('tests/'):
        return Path('shared') / path
    if name == 'README.md':
        return Path('shared/REPRODUCTION_ORIGINAL.md')
    return Path('shared') / path


RESTORER = '''"""Restore exact original paths before running code or notebooks."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New empty directory for the runnable workspace')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    entries = json.loads((root / 'MANIFEST.json').read_text())['files']
    for item in entries:
        source = root / item['submission_path']
        h = hashlib.sha256()
        with source.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != item['sha256']:
            raise ValueError('Hash mismatch: ' + str(source))
    print('Verified', len(entries), 'files')
    if args.output is None:
        return
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use an empty or new output directory')
    out.mkdir(parents=True, exist_ok=True)
    for item in entries:
        target = out / item['original_path']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / item['submission_path'], target)
    print('Restored workspace:', out)
    print('Read README.md there before running experiments.')

if __name__ == '__main__':
    main()
'''

README = '''# ML886 submission candidate

This is a section-organized review candidate, not a claim that the included PDF
has been corrected. See review/REVIEW.md and review/report_patch.tex before handing in.
The report snapshot is the 23-page PDF downloaded on December 13, 2026 at 17:29.
Live source and the compiled preview were subsequently verified using the
Columbia.edu Chrome profile; see review/REVIEW.md. The PDF snapshot is unchanged. Only the scoring-equation line wrap was later
changed in Overleaf; download its current PDF before handing in the report.

| Folder | Scope |
|---|---|
| sec1_data_features | Data preparation and feature engineering (shared contributions) |
| sec2_linear_models | Historical mean, OLS, Lasso (Yuxin Jin) |
| sec3_random_forest | RF tuning and replay (Jinyun Ye) |
| sec4_xgboost | XGBoost tuning and replay (Hosung Ahn) |
| sec5_evaluation | Yuetong Lin's comparisons and Xin Yu's controlled experiments/final runner |
| sec6_or_extension | Repositioning code, protocols and saved summaries (Hosung Ahn) |
| shared | Common input policy, tree encoder, dependencies, tests, shared 2023 archives |
| report | Unmodified reviewed PDF and instructor's assignment |

Ownership is a navigation aid inferred from report and git history, not exclusive
authorship. Data and feature notebooks include shared contributions (including
Yuxin Jin's input-policy and month-encoding changes). The tree encoder is shared.
Report-facing section numbers are used above; original notebook filenames remain
unchanged, including two notebooks numbered 08.

## Reproduce safely

Code and notebooks retain their original relative-path contracts. First restore
the runnable layout into a NEW directory; do not run scripts directly from the
organized section folders.

```bash
python3 prepare_workspace.py                         # verify all file hashes
python3 prepare_workspace.py --output ../ML886_reproduction
cd ../ML886_reproduction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-baselines.txt
python -m unittest discover -s tests -v
```

Read the restored README.md for exact per-section commands and dependencies.
Use a separate environment for pinned requirements-trees.txt where needed.
Executed notebooks can be read without rerunning; their default saved-run paths
may be local and absent from this archive. To regenerate Section 2 from matching
features, set RUN_TRAINING=True in notebook 05 and keep RUN_FINAL_TEST=False.

The shared features_v2.zip contains 2023 validation/selection inputs. It does NOT
provide the 2024 feature export required by the final evaluator. Raw trips, local
environments, fitted models, and final per-row prediction Parquets are excluded.
Public-data download and extended-feature preparation instructions remain in the
restored README.md and OR_extension/README.md. No final test was refit while
building this package. The package is about 250 MB because it retains three
committed shared feature/prediction archives; check your upload-size allowance.

Each MANIFEST.json record maps an organized file to its exact original path and
SHA-256. prepare_workspace.py verifies contents before copying, and refuses a
nonempty output directory. It needs only the Python standard library.
'''


def build(output, report):
    if output.exists():
        raise ValueError(f'Use a new output directory: {output}')
    files = [Path(p) for p in subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()]
    # Include review artifacts even when building before their first commit.
    for parent in ('submission_review', 'section2_results/supplementary'):
        files.extend(p.relative_to(ROOT) for p in (ROOT / parent).rglob('*') if p.is_file())
    files = sorted(set(files))
    output.mkdir(parents=True)
    entries = []
    for path in files:
        source = ROOT / path
        if not source.is_file():
            continue
        dest = destination(path)
        target = output / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        entries.append(dict(original_path=path.as_posix(), submission_path=dest.as_posix(), sha256=sha256(target)))
    for source, name in ((report, 'REPORT_REVIEWED_SNAPSHOT.pdf'), (ROOT / 'nyc_cars_project.pdf', 'INSTRUCTOR_REQUIREMENTS.pdf')):
        target = output / 'report' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        entries.append(dict(original_path='submission_review/' + name, submission_path='report/' + name, sha256=sha256(target)))
    for notebook_name in ('01_data_preparation.ipynb', '02_feature_engineering.ipynb'):
        notebook = json.loads((ROOT / notebook_name).read_text())
        code = '# Exported from ' + notebook_name + '; run from the restored workspace root.\n'
        code += '\n'.join('# %%\n' + ''.join(c['source']) + '\n' for c in notebook['cells'] if c['cell_type'] == 'code')
        compile(code, notebook_name.replace('.ipynb', '.py'), 'exec')
        relative = Path('sec1_data_features/code') / notebook_name.replace('.ipynb', '.py')
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code)
        entries.append(dict(original_path=notebook_name.replace('.ipynb', '.py'), submission_path=relative.as_posix(), sha256=sha256(target)))
    (output / 'prepare_workspace.py').write_text(RESTORER)
    (output / 'README.md').write_text(README)
    manifest = dict(source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    working_tree_changes_included=True, report_snapshot=str(report), files=entries)
    (output / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                z.write(path, Path(output.name) / path.relative_to(output))
    print(json.dumps(dict(folder=str(output), archive=str(archive), files=len(entries), archive_bytes=archive.stat().st_size), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve(), args.report.resolve())

"""Package the six-section repository without training or changing results."""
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


def build(output, report=None):
    archive = output.with_suffix('.zip')
    if output.exists() or archive.exists():
        raise ValueError('Use a new output directory and archive path')
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for entry in manifest['files']:
        path = ROOT / entry['submission_path']
        if sha256(path) != entry['sha256']:
            raise ValueError(f'Manifest hash mismatch: {path}')
    files = subprocess.check_output(['git', 'ls-files'], cwd=ROOT, text=True).splitlines()
    if 'MANIFEST.json' not in files:
        raise ValueError('Stage the complete organized layout before packaging')
    output.mkdir(parents=True)
    for name in files:
        source, target = ROOT / name, output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    if report:
        target = output / 'report' / 'FINAL_REPORT.pdf'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, target)
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                z.write(path, Path(output.name) / path.relative_to(output))
    print(json.dumps(dict(folder=str(output), archive=str(archive),
                          files=len(files), archive_bytes=archive.stat().st_size), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Optional current PDF exported from Overleaf')
    args = parser.parse_args()
    build(args.output.resolve(), args.report.resolve() if args.report else None)

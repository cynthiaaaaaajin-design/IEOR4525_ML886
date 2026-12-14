"""Restore exact original paths before running code or notebooks."""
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

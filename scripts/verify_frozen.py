"""Verify historical final-holdout code hashes, without editing the manifest."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def verify():
    m = json.loads((ROOT / 'results_holdout/final_holdout_manifest.json').read_text())
    for name, expected in m['code_sha256'].items():
        path = ROOT / name if (ROOT / name).is_file() else ROOT / 'src/proact_icpm' / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f'Frozen hash mismatch: {path}')
        print(f'OK {path.relative_to(ROOT)}')

if __name__ == '__main__':
    verify()

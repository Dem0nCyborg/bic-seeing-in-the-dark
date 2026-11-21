"""Generate or verify tests/lowlight_checksums.json (plan Phase 1).

  python scripts/make_checksums.py            # verify against the committed file
  python scripts/make_checksums.py --write    # (re)generate it; only when the plan allows

One SHA-256 per (dataset, split, photons, sigma_read) counts array, plus the labels.
Verification on two machines (e.g. Colab and iLab) is a Phase 1 Exit Gate item.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lowlight import compute_checksums  # noqa: E402
from src.utils import DATASETS, REPO_ROOT, env_versions  # noqa: E402

CHECKSUM_FILE = REPO_ROOT / "tests" / "lowlight_checksums.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="regenerate the committed file")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    args = ap.parse_args()

    sums = compute_checksums(args.datasets)
    if args.write:
        env = env_versions()
        doc = {
            "generated_with": {k: env[k] for k in ("python", "platform", "numpy", "torch", "torchvision")},
            "checksums": dict(sorted(sums.items())),
        }
        if CHECKSUM_FILE.exists():  # keep entries for datasets not regenerated
            old = json.loads(CHECKSUM_FILE.read_text())["checksums"]
            doc["checksums"] = dict(sorted({**old, **sums}.items()))
        CHECKSUM_FILE.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {len(doc['checksums'])} checksums to {CHECKSUM_FILE}")
        return 0

    ref = json.loads(CHECKSUM_FILE.read_text())["checksums"]
    bad = [k for k, v in sums.items() if ref.get(k) != v]
    print(f"checked {len(sums)} arrays: {len(sums) - len(bad)} match, {len(bad)} differ")
    for k in bad:
        print("  MISMATCH", k)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())

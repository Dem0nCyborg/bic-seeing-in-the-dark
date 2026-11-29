"""Collect every run's eval.csv into results/metrics_all.csv (plan §3.5).

    python scripts/collect_results.py [--runs-dir runs] [--out results/metrics_all.csv]

Concatenates ``runs/{run_id}/eval.csv`` for every core run directory (``{dataset}_P{n}_s{seed}``),
ordered by dataset, pipeline and seed, with the exact plan §3.5 columns and the cell values copied
unchanged. Prints expected vs actual run and row counts for every dataset that has runs. Expected =
the core pipeline set of the track (plan §1.3) x the training seeds in base.yaml x 15 rows per
normalization mode (P1 and P5 also have fixed exposure).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.evaluate import EVAL_COLUMNS  # noqa: E402
from src.pipelines import eval_norm_modes  # noqa: E402
from src.utils import CONFIG_DIR, DATASETS, RESULTS_DIR, RUNS_DIR, load_yaml, make_run_id  # noqa: E402

RUN_RE = re.compile(r"^(mnist|fmnist|cifar10g)_(P[1-8])_s(\d+)$")
N_LEVELS = 15
CORE_SMALL = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
CORE_CIFAR = {"compressed": ["P1", "P3", "P4", "P5", "P6"], "standard": CORE_SMALL}


def core_pipelines(dataset: str, track: str | None = None) -> list[str]:
    if dataset != "cifar10g":
        return list(CORE_SMALL)
    track = track or load_yaml(CONFIG_DIR / "base.yaml")["track"]
    return list(CORE_CIFAR[track])


def expected_runs(dataset: str, seeds=None, track: str | None = None) -> list[str]:
    seeds = seeds if seeds is not None else load_yaml(CONFIG_DIR / "base.yaml")["training"]["seeds"]
    return [make_run_id(dataset, p, s) for p in core_pipelines(dataset, track) for s in seeds]


def expected_rows(datasets, seeds=None, track: str | None = None) -> int:
    return sum(N_LEVELS * len(eval_norm_modes(RUN_RE.match(r).group(2)))
               for d in datasets for r in expected_runs(d, seeds, track))


def _sort_key(run_id: str):
    d, p, s = RUN_RE.match(run_id).groups()
    return DATASETS.index(d), int(p[1:]), int(s)


def collect(runs_dir: str | Path = RUNS_DIR) -> pd.DataFrame:
    """All core eval.csv files concatenated (string cells, so values are copied unchanged)."""
    runs_dir = Path(runs_dir)
    ids = sorted((p.name for p in runs_dir.iterdir() if p.is_dir() and RUN_RE.match(p.name)
                  and (p / "eval.csv").exists()), key=_sort_key)
    frames = []
    for rid in ids:
        df = pd.read_csv(runs_dir / rid / "eval.csv", dtype=str, keep_default_na=False)
        if list(df.columns) != EVAL_COLUMNS:
            raise ValueError(f"{rid}/eval.csv columns differ from plan §3.5")
        if set(df["run_id"]) != {rid}:
            raise ValueError(f"{rid}/eval.csv has run_id {sorted(set(df['run_id']))}")
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=EVAL_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--out", default=str(RESULTS_DIR / "metrics_all.csv"))
    a = ap.parse_args(argv)

    df = collect(a.runs_dir)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows from {df['run_id'].nunique()} runs to {out}")

    ok = True
    present = [d for d in DATASETS if (df["dataset"] == d).any()]
    for d in present:
        exp_ids = expected_runs(d)
        got = set(df.loc[df["dataset"] == d, "run_id"])
        n_exp, n_got = expected_rows([d]), int((df["dataset"] == d).sum())
        missing = [r for r in exp_ids if r not in got]
        print(f"  {d:9s} runs {len(got)}/{len(exp_ids)}  rows {n_got}/{n_exp} (actual/expected)"
              + (f"  missing: {' '.join(missing)}" if missing else ""))
        ok &= n_got == n_exp and not missing
    print(f"total rows: expected {expected_rows(present)}, actual {len(df)}  ->  {'OK' if ok else 'MISMATCH'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

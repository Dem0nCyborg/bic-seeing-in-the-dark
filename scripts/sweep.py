"""Sweep launcher (plan §3.4, §5 Phase 4).

    python scripts/sweep.py --datasets mnist fmnist --pipelines P1 P2 P3 P4 P5 P6 P7 --seeds 0 1 2 [--slurm]

Builds the run list (dataset x pipeline x seed, run_id ``{dataset}_{pipeline}_s{seed}``) and skips
runs that are already complete (trained and evaluated). The remaining runs are either

* run here, one after another (train, then evaluate), or
* with ``--slurm``, submitted as one Slurm job array (``scripts/slurm/array_run.sh``). Each array
  task trains with ``--resume`` and then evaluates, so a requeued or re-submitted task continues
  from ``last.pt`` and a finished one is skipped.

Before submitting, the script checks that the working tree has no uncommitted changes to tracked
files (every run must record the same clean commit) and that the datasets are downloaded (compute
nodes may be offline). ``--dry-run`` prints the plan without running or submitting anything.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipelines import eval_norm_modes  # noqa: E402
from src.utils import DATASETS, PIPELINES, RUNS_DIR, load_yaml, make_run_id  # noqa: E402

N_LEVELS = 15  # (photons, sigma_read) pairs per norm mode (plan §3.5)
ARRAY_SCRIPT = "scripts/slurm/array_run.sh"
# Amarel: only Ampere (A100) and Ada Lovelace (L40S) nodes; the pinned CUDA 12.9 PyTorch build has
# no kernels for the partition's Volta (V100) nodes.
CLUSTER_FLAGS = {
    "amarel": ["--partition=gpu", "--gres=gpu:1", "--constraint=ampere|adalovelace"],
    "ilab": ["-G", "1"],
}


def run_list(datasets, pipelines, seeds) -> list[tuple[str, str, int]]:
    """(dataset, pipeline, seed) in a fixed order: dataset, then pipeline, then seed."""
    return [(d, p, int(s)) for d, p, s in product(datasets, pipelines, seeds)]


def expected_eval_rows(pipeline: str) -> int:
    return N_LEVELS * len(eval_norm_modes(pipeline))


def _csv_rows(path: Path) -> int:
    with open(path, newline="") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def run_status(run_dir: str | Path) -> str:
    """``missing`` | ``partial`` (training not finished) | ``trained`` (not evaluated, or the
    evaluation is incomplete or older than the training) | ``complete``."""
    run_dir = Path(run_dir)
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.exists():
        return "missing"
    cfg = load_yaml(cfg_path)
    run = cfg.get("run") or {}
    if run.get("status") != "complete" or not (run_dir / "model.pt").exists():
        return "partial"
    evaluated = ("evaluation_run" in cfg and (run_dir / "eval.csv").exists()
                 and (run_dir / "preds.npz").exists()
                 and _csv_rows(run_dir / "eval.csv") == expected_eval_rows(run["pipeline"]))
    return "complete" if evaluated else "trained"


def git_dirty() -> bool | None:
    """True if tracked files have uncommitted changes; None if git cannot run here."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return bool(out)


def datasets_ready(datasets) -> list[str]:
    """Datasets that are NOT available offline under data/."""
    from src.data import get_dataset_numpy

    missing = []
    for d in datasets:
        try:
            get_dataset_numpy(d, "test")
            get_dataset_numpy(d, "train")
        except RuntimeError:
            missing.append(d)
    return missing


def write_runlist(runs, path: Path) -> None:
    path.write_text("".join(f"{d} {p} {s}\n" for d, p, s in runs))


def run_local(runs, device_name: str | None, resume: bool) -> int:
    import torch  # noqa: F401  (imported here so --dry-run and --slurm stay light)

    from src.evaluate import evaluate_run, resolve_device
    from src.train import train_run

    device = resolve_device(device_name)
    failed = []
    for i, (d, p, s) in enumerate(runs, 1):
        rid = make_run_id(d, p, s)
        print(f"\n=== [{i}/{len(runs)}] {rid} on {device} at {time.strftime('%H:%M:%S')} ===", flush=True)
        try:
            if run_status(RUNS_DIR / rid) != "trained":
                train_run(d, p, s, resume=resume, device=device)
            evaluate_run(RUNS_DIR / rid, device)
        except RuntimeError as e:
            print(f"{rid}: FAILED: {e}", flush=True)
            failed.append(rid)
    if failed:
        print(f"\n{len(failed)} run(s) failed: {' '.join(failed)}")
    return 1 if failed else 0


def submit_slurm(runs, cluster: str, max_parallel: int | None, dry_run: bool) -> int:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    listfile = REPO_ROOT / f"slurm-runlist-{stamp}.txt"
    array = f"0-{len(runs) - 1}" + (f"%{max_parallel}" if max_parallel else "")
    cmd = ["sbatch", f"--array={array}", *CLUSTER_FLAGS[cluster], ARRAY_SCRIPT, listfile.name]
    print("sbatch command:", " ".join(cmd))
    if dry_run:
        return 0
    write_runlist(runs, listfile)
    res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    print(res.stdout.strip() or res.stderr.strip())
    if res.returncode == 0:
        print(f"run list: {listfile.name}; logs: slurm-bic-sweep-<jobid>_<task>.out")
    return res.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", required=True, choices=DATASETS)
    ap.add_argument("--pipelines", nargs="+", required=True, choices=PIPELINES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--slurm", action="store_true", help="submit the pending runs as one Slurm array")
    ap.add_argument("--cluster", choices=sorted(CLUSTER_FLAGS), default="amarel")
    ap.add_argument("--max-parallel", type=int, default=None, help="Slurm array throttle (%%N)")
    ap.add_argument("--resume", action="store_true",
                    help="local runs: continue unfinished runs from last.pt (Slurm tasks always resume)")
    ap.add_argument("--device", default=None, help="local runs: cuda / cpu / mps")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    a = ap.parse_args(argv)

    runs = run_list(a.datasets, a.pipelines, a.seeds)
    status = {r: run_status(RUNS_DIR / make_run_id(*r)) for r in runs}
    pending = [r for r in runs if status[r] != "complete"]
    counts = {k: sum(v == k for v in status.values()) for k in ("complete", "trained", "partial", "missing")}
    print(f"{len(runs)} runs: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for r in pending:
        print(f"  pending  {make_run_id(*r):18s} ({status[r]})")
    if not pending:
        print("nothing to do")
        return 0

    dirty = git_dirty()
    if dirty:
        print("ERROR: tracked files have uncommitted changes; commit first so every run records one clean commit")
        return 2
    if dirty is None:
        print("WARNING: git cannot run here, so the clean-checkout check was skipped")
    missing = datasets_ready(sorted(set(r[0] for r in pending)))
    if missing:
        print(f"ERROR: datasets not downloaded: {missing}. On a node with internet run:\n"
              "  python -c \"from src.data import download_all; download_all()\"")
        return 2

    if a.slurm:
        return submit_slurm(pending, a.cluster, a.max_parallel, a.dry_run)
    if a.dry_run:
        return 0
    return run_local(pending, a.device, a.resume)


if __name__ == "__main__":
    raise SystemExit(main())

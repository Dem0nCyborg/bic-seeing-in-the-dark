"""Time training epochs of the small SNN and CNN on this machine (plan Phase 2, sweep planning).

Usage:  python scripts/time_epoch.py [--dataset mnist] [--pipelines P1 P5] [--epochs 2] [--device cuda]

Trains each pipeline for a few epochs into a temporary directory (nothing is written to runs/)
and prints the time per epoch. The first epoch includes CUDA warm-up, so the last epoch is
the number to use. Paste the output into the phase handover.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import device_name, resolve_device  # noqa: E402
from src.train import train_run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--pipelines", nargs="+", default=["P1", "P5"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    device = resolve_device(a.device)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for pid in a.pipelines:
            cfg = train_run(a.dataset, pid, 0, device=device, runs_dir=tmp, max_epochs=a.epochs)
            run_dir = Path(tmp) / cfg["run"]["run_id"]
            import pandas as pd
            log = pd.read_csv(run_dir / "train_log.csv")
            results.append((pid, cfg["run"]["pipeline_spec"]["model"], log["epoch_time_s"].tolist()))
    print(f"\n=== epoch times on {device_name(device)} ({a.dataset}, train+val per epoch) ===")
    for pid, model, times in results:
        print(f"{pid} ({model}): " + ", ".join(f"{t:.1f} s" for t in times) + f"  -> use {times[-1]:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

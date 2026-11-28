"""Check the Phase 2 Exit Gate on finished runs (plan §5, Phase 2).

Usage:  python scripts/check_phase2_gate.py [--runs-dir runs] [--no-data]

For runs/mnist_P1_s0, mnist_P2_s0, mnist_P5_s0 it checks:
  * files of plan §3.5 exist, last.pt is gone, config status is complete, model.pt loads on CPU;
  * eval.csv has the exact column order, 15 rows per norm mode, matching preds.npz keys (int8);
  * (with the MNIST download) accuracy recomputed from preds.npz equals eval.csv;
  * clean test accuracy P1 >= 97%, P2 >= 95%, P5 >= 98.5%;
  * accuracy at 1 photon (sigma_read 0, native norm) is clearly below clean (>= 5 points);
  * P1 with norm_eval = fixed: spikes per image fall as light drops (1000 -> 1 photons).
Prints a table for the handover and exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import EVAL_COLUMNS, load_run, preds_key  # noqa: E402
from src.pipelines import eval_norm_modes  # noqa: E402
from src.utils import load_yaml  # noqa: E402

GATE = {"P1": 0.97, "P2": 0.95, "P5": 0.985}
DROP_MIN = 0.05
LEVELS = [1000, 300, 100, 30, 10, 3, 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--no-data", action="store_true", help="skip the check that needs the MNIST download")
    a = ap.parse_args()
    fails: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("  PASS  " if ok else "  FAIL  ") + msg)
        if not ok:
            fails.append(msg)

    labels = None
    if not a.no_data:
        from src.data import get_dataset_numpy
        labels = get_dataset_numpy("mnist", "test")[1]

    summary = []
    for pid, thr in GATE.items():
        rd = Path(a.runs_dir) / f"mnist_{pid}_s0"
        print(f"\n{rd}")
        for f in ("config.yaml", "model.pt", "train_log.csv", "eval.csv", "preds.npz"):
            check((rd / f).exists(), f"{f} exists")
        check(not (rd / "last.pt").exists(), "last.pt removed after training")
        if fails and not (rd / "eval.csv").exists():
            continue
        cfg = load_yaml(rd / "config.yaml")
        check(cfg["run"]["status"] == "complete", f"training status complete (best epoch {cfg['run'].get('best_epoch')})")
        check(not cfg["run"].get("debug"), "no smoke-test limits used")
        commit = str(cfg["run"].get("git_commit", "unknown"))
        check(commit != "unknown" and "dirty" not in commit, f"git commit recorded ({commit[:12]})")
        load_run(rd, "cpu")
        check(True, "model.pt loads on CPU")

        df = pd.read_csv(rd / "eval.csv")
        check(list(df.columns) == EVAL_COLUMNS, "eval.csv column order = plan §3.5")
        modes = eval_norm_modes(pid)
        check(len(df) == 15 * len(modes), f"{len(df)} rows (expected {15 * len(modes)})")
        check(df.duplicated(["photons", "sigma_read", "norm_eval"]).sum() == 0, "no duplicate rows")
        check(df["accuracy"].between(0, 1).all() and not df["accuracy"].isna().any(), "accuracies in [0, 1]")
        preds = np.load(rd / "preds.npz")
        keys = {preds_key(float(r.photons), r.sigma_read, r.norm_eval) for r in df.itertuples()}
        check(set(preds.files) == keys, "preds.npz keys match eval.csv rows")
        check(all(preds[k].dtype == np.int8 and preds[k].shape == (10000,) for k in preds.files),
              "preds.npz arrays are int8 [10000]")
        if labels is not None:
            worst = max(abs((preds[preds_key(float(r.photons), r.sigma_read, r.norm_eval)] == labels).mean()
                            - r.accuracy) for r in df.itertuples())
            check(worst < 1e-9, "accuracy recomputed from preds.npz matches eval.csv")

        nat = df[(df.norm_eval == modes[0]) & (df.sigma_read == 0)].copy()
        nat["p"] = nat["photons"].astype(float)
        clean = float(nat.loc[np.isinf(nat.p), "accuracy"].iloc[0])
        one = float(nat.loc[nat.p == 1, "accuracy"].iloc[0])
        check(clean >= thr, f"clean accuracy {clean:.4f} >= {thr}")
        check(clean - one >= DROP_MIN, f"1-photon accuracy {one:.4f} is {100 * (clean - one):.1f} points below clean")
        row = {"pipeline": pid, "clean": clean, "acc_1000": float(nat.loc[nat.p == 1000, "accuracy"].iloc[0]),
               "acc_10": float(nat.loc[nat.p == 10, "accuracy"].iloc[0]), "acc_1": one,
               "best_epoch": cfg["run"].get("best_epoch"), "epochs": cfg["run"].get("epochs_trained"),
               "s_per_epoch": cfg["run"].get("mean_epoch_time_s"), "device": cfg["run"].get("device_name")}
        if pid == "P1":
            fx = df[(df.norm_eval == "fixed") & (df.sigma_read == 0)].copy()
            fx["p"] = fx["photons"].astype(float)
            sp = [float(fx.loc[fx.p == p, "spikes_per_img"].iloc[0]) for p in LEVELS]
            mono = all(x > y for x, y in zip(sp, sp[1:]))
            check(mono, "P1 fixed: spikes/img fall as light drops: " + " > ".join(f"{s:.0f}" for s in sp))
        summary.append(row)

    print("\n" + pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)} checks)")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())

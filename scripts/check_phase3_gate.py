"""Check the Phase 3 Exit Gate (plan §5, Phase 3).

Usage:  python scripts/check_phase3_gate.py [--runs-dir runs] [--no-data]

* configs/retina.yaml is FROZEN with every value filled (sigma_c, sigma_a, eps_rel, 6 gains);
* results/tuning_retina.csv has the 9 grid points, and the selected values match retina.yaml;
* Fig 2 exists;
* pilots runs/mnist_{P3,P4,P6,P7}_s0: plan §3.5 files, complete, loads on CPU, eval.csv schema and
  15 rows, preds.npz keys/dtype, (with the MNIST download) accuracy recomputed from preds.npz,
  the run used the frozen retina values, front-end MACs > 0;
* clean MNIST test accuracy P3 >= 96%, P4 >= 96%, P7 >= 96%, P6 >= 98%.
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
from src.pipelines import frontend_macs  # noqa: E402
from src.utils import CONFIG_DIR, DATASETS, RESULTS_DIR, load_yaml  # noqa: E402

GATE = {"P3": 0.96, "P4": 0.96, "P6": 0.98, "P7": 0.96}
RETINA_KEYS = ("sigma_c", "sigma_a", "eps_rel")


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

    print("configs/retina.yaml")
    rc = load_yaml(CONFIG_DIR / "retina.yaml")
    check(rc.get("status") == "FROZEN", f"status {rc.get('status')}")
    check(all(rc.get(k) is not None for k in RETINA_KEYS),
          "sigma_c, sigma_a, eps_rel = " + ", ".join(str(rc.get(k)) for k in RETINA_KEYS))
    gains = rc.get("gains") or {}
    vals = [(gains.get(ds) or {}).get(g) for ds in DATASETS for g in ("g", "c_adapt")]
    check(all(v is not None and v > 0 for v in vals), f"6 gains filled: {vals}")
    check(rc.get("sigma_s_ratio") == 2.0 and abs(rc.get("cifar_sigma_scale", 0) - 32 / 28) < 1e-12,
          "sigma_s = 2 sigma_c, CIFAR scale 32/28")

    print("\nresults/tuning_retina.csv")
    tpath = RESULTS_DIR / "tuning_retina.csv"
    check(tpath.exists(), "exists")
    if tpath.exists():
        t = pd.read_csv(tpath)
        check(len(t) == 9 and (t.step == "dog").sum() == 3 and (t.step == "adapt").sum() == 6, f"{len(t)} rows (3 dog + 6 adapt)")
        sd, sa = t[(t.step == "dog") & (t.selected == 1)], t[(t.step == "adapt") & (t.selected == 1)]
        check(len(sd) == 1 and float(sd.sigma_c.iloc[0]) == rc.get("sigma_c"), "selected sigma_c matches retina.yaml")
        check(len(sa) == 1 and float(sa.sigma_a.iloc[0]) == rc.get("sigma_a")
              and float(sa.eps_rel.iloc[0]) == rc.get("eps_rel"), "selected sigma_a, eps_rel match retina.yaml")
    check((RESULTS_DIR / "figures" / "fig2_retina_frontend.png").exists(), "Fig 2 exists")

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
        if not (rd / "eval.csv").exists() or not (rd / "config.yaml").exists():
            continue
        cfg = load_yaml(rd / "config.yaml")
        check(cfg["run"]["status"] == "complete", f"training status complete (best epoch {cfg['run'].get('best_epoch')})")
        check(not cfg["run"].get("debug"), "no smoke-test limits used")
        commit = str(cfg["run"].get("git_commit", "unknown"))
        # inside Amarel jobs git cannot run, so the hash ends in "-nodirtycheck" (accepted); "-dirty" is not
        check(commit != "unknown" and not commit.endswith("-dirty"), f"git commit recorded ({commit})")
        r = cfg.get("retina") or {}
        same = r.get("status") == "FROZEN" and all(r.get(k) == rc.get(k) for k in RETINA_KEYS) \
            and r.get("gains") == rc.get("gains")
        check(same, "run used the frozen retina.yaml values")
        load_run(rd, "cpu")
        check(True, "model.pt loads on CPU")

        df = pd.read_csv(rd / "eval.csv")
        check(list(df.columns) == EVAL_COLUMNS, "eval.csv column order = plan §3.5")
        check(len(df) == 15 and set(df.norm_eval) == {"local" if pid != "P3" else "global"},
              f"{len(df)} rows, norm_eval {sorted(set(df.norm_eval))}")
        check(df.duplicated(["photons", "sigma_read", "norm_eval"]).sum() == 0, "no duplicate rows")
        check(df["accuracy"].between(0, 1).all() and not df["accuracy"].isna().any(), "accuracies in [0, 1]")
        fe = frontend_macs(pid, "mnist", rc)
        check(fe > 0 and (df.frontend_macs_per_img == fe).all(), f"frontend_macs_per_img = {fe}")
        preds = np.load(rd / "preds.npz")
        keys = {preds_key(float(x.photons), x.sigma_read, x.norm_eval) for x in df.itertuples()}
        check(set(preds.files) == keys, "preds.npz keys match eval.csv rows")
        check(all(preds[k].dtype == np.int8 and preds[k].shape == (10000,) for k in preds.files),
              "preds.npz arrays are int8 [10000]")
        if labels is not None:
            worst = max(abs((preds[preds_key(float(x.photons), x.sigma_read, x.norm_eval)] == labels).mean()
                            - x.accuracy) for x in df.itertuples())
            check(worst < 1e-9, "accuracy recomputed from preds.npz matches eval.csv")

        nat = df[df.sigma_read == 0].copy()
        nat["p"] = nat["photons"].astype(float)
        acc = {p: float(nat.loc[nat.p == p, "accuracy"].iloc[0]) for p in (math.inf, 1000, 10, 3, 1)}
        check(acc[math.inf] >= thr, f"clean accuracy {acc[math.inf]:.4f} >= {thr}")
        if cfg["run"]["pipeline_spec"]["model"] == "snn":
            sp = float(nat.loc[np.isinf(nat.p), "spikes_per_img"].iloc[0])
            check(sp > 0, f"spikes/img at clean {sp:.0f} > 0")
        r1 = df[(df.sigma_read == 1) & (df.photons.astype(float) == 1)]
        summary.append({"pipeline": pid, "clean": acc[math.inf], "acc_1000": acc[1000], "acc_10": acc[10],
                        "acc_3": acc[3], "acc_1": acc[1], "acc_1_r1": float(r1.accuracy.iloc[0]),
                        "spikes_clean": nat.loc[np.isinf(nat.p), "spikes_per_img"].iloc[0],
                        "E_total_uJ": float(nat.loc[np.isinf(nat.p), "energy_total_pJ"].iloc[0]) / 1e6,
                        "best_epoch": cfg["run"].get("best_epoch"), "epochs": cfg["run"].get("epochs_trained"),
                        "s_per_epoch": cfg["run"].get("mean_epoch_time_s"), "device": cfg["run"].get("device_name")})

    if summary:
        print("\n" + pd.DataFrame(summary).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)} checks)")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())

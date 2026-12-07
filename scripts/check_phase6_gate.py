"""Phase 6 Exit Gate checker (explainability).

    python scripts/check_phase6_gate.py [--no-data]

Checks (plan Phase 6):
* ``configs/xai_images.yaml`` filled: 16 stratified test indices per dataset, seed 123 (with the
  dataset download: indices and labels re-derived and compared).
* ``results/xai_precision.csv`` complete: MNIST and F-MNIST x seed-0 P1-P7 x 8 levels (112 rows),
  1,000 images each, values in range, predictions agree with the runs' ``preds.npz``.
* Sanity: P5 on clean MNIST has precision lift > 1.
* ``results/deletion.csv`` complete: every dataset in scope x seed-0 pipelines x deletion levels of
  the track x 6 fractions, 500 images; area under the curve recomputes; the 0% point matches the
  accuracy from ``preds.npz`` on the same images.
* Fig 6 for every dataset; ``results/xai_cams.npz`` has every map.
* ``configs/retina.yaml`` still FROZEN with the values every run was trained with.
Prints PASS/FAIL per item and an overall RESULT.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import xai  # noqa: E402
from src.utils import load_yaml  # noqa: E402

PIPES = {"mnist": [f"P{i}" for i in range(1, 8)], "fmnist": [f"P{i}" for i in range(1, 8)],
         "cifar10g": ["P1", "P3", "P4", "P5", "P6"]}
PHOTONS = ["inf", "1000", "300", "100", "30", "10", "3", "1"]
DEL_LEVELS = {"compressed": ["inf", "3"], "standard": ["inf", "30", "3"]}
NATIVE = {"P1": "global", "P2": "global", "P3": "global", "P4": "local", "P5": "global", "P6": "local", "P7": "local"}
RETINA_KEYS = ("status", "sigma_c", "sigma_a", "eps_rel")

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def preds_for(ds: str, pid: str, photons: str) -> np.ndarray:
    key = f"p{photons}_r0_{NATIVE[pid]}"
    return np.load(REPO / "runs" / f"{ds}_{pid}_s0" / "preds.npz")[key].astype(np.int64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-data", action="store_true", help="skip checks that need the dataset download")
    args = ap.parse_args(argv)
    labels = {}
    if not args.no_data:
        from src.data import get_dataset_numpy
        labels = {ds: get_dataset_numpy(ds, "test")[1] for ds in PIPES}

    # ---- XAI images
    sel = load_yaml(REPO / "configs" / "xai_images.yaml")
    ok = sel.get("status") == "FROZEN" and sel.get("selection_seed") == 123
    for ds in PIPES:
        idx, lab = sel["indices"][ds], sel["labels"][ds]
        ok &= len(idx) == 16 and len(set(idx)) == 16
        ok &= sorted(np.bincount(lab, minlength=10).tolist()) == [1] * 4 + [2] * 6
        if labels:
            ok &= idx == xai.select_xai_indices(labels[ds]) and lab == [int(labels[ds][i]) for i in idx]
    check("configs/xai_images.yaml: 16 stratified indices per dataset (seed 123)", ok,
          "re-derived from the test labels" if labels else "labels not re-derived (--no-data)")

    # ---- precision CSV
    prec = pd.read_csv(REPO / "results" / "xai_precision.csv", dtype={"photons": str})
    check("xai_precision.csv columns", list(prec.columns) == [
        "dataset", "pipeline", "model", "seed", "photons", "sigma_read", "norm_eval", "n_images", "n_valid",
        "accuracy", "precision", "mask_fraction", "lift", "pred_agreement"])
    want = {(ds, p, ph) for ds in ("mnist", "fmnist") for p in PIPES[ds] for ph in PHOTONS}
    have = list(zip(prec.dataset, prec.pipeline, prec.photons))
    check("xai_precision.csv complete (MNIST, F-MNIST x P1-P7 x 8 levels)",
          set(have) == want and len(have) == len(want), f"{len(have)} rows, expected {len(want)}")
    native_ok = all(NATIVE[p] == n for p, n in zip(prec.pipeline, prec.norm_eval))
    check("precision rows: seed 0, sigma_read 0, native norm, 1,000 images",
          (prec.seed == 0).all() and (prec.sigma_read == 0).all() and native_ok and (prec.n_images == 1000).all())
    vals = prec[["precision", "mask_fraction", "lift", "accuracy"]]
    check("precision values finite and in range",
          bool(np.isfinite(vals.to_numpy()).all() and prec.precision.between(0, 1).all()
               and prec.mask_fraction.between(0, 1).all() and (prec.n_valid > 0).all()),
          f"n_valid {prec.n_valid.min()}-{prec.n_valid.max()} of 1000")
    check("predictions in the Grad-CAM pass agree with preds.npz (>= 0.99)", (prec.pred_agreement >= 0.99).all(),
          f"min {prec.pred_agreement.min():.4f}")
    p5 = prec[(prec.dataset == "mnist") & (prec.pipeline == "P5") & (prec.photons == "inf")]
    lift = float(p5.lift.iloc[0]) if len(p5) else float("nan")
    check("Sanity: P5 on clean MNIST has precision lift > 1", lift > 1,
          f"lift {lift:.3f} (precision {float(p5.precision.iloc[0]):.3f}, mask {float(p5.mask_fraction.iloc[0]):.3f})")

    # ---- deletion CSV
    dele = pd.read_csv(REPO / "results" / "deletion.csv", dtype={"photons": str})
    check("deletion.csv columns", list(dele.columns) == [
        "dataset", "pipeline", "model", "seed", "photons", "sigma_read", "norm_eval", "n_images",
        "frac_deleted", "accuracy", "audc"])
    track = load_yaml(REPO / "configs" / "base.yaml")["track"]
    fr = list(xai.DELETION_FRACTIONS)
    want = {(ds, p, ph, f) for ds in PIPES for p in PIPES[ds] for ph in DEL_LEVELS[track] for f in fr}
    have = list(zip(dele.dataset, dele.pipeline, dele.photons, dele.frac_deleted.round(3)))
    check(f"deletion.csv complete (all datasets, seed-0 pipelines, levels {DEL_LEVELS[track]}, 6 fractions)",
          set(have) == want and len(have) == len(want), f"{len(have)} rows, expected {len(want)}")
    check("deletion rows: seed 0, sigma_read 0, 500 images, accuracy in [0, 1]",
          (dele.seed == 0).all() and (dele.sigma_read == 0).all() and (dele.n_images == 500).all()
          and dele.accuracy.between(0, 1).all())
    audc_ok, base_ok, worst = True, True, 0.0
    for (ds, pid, ph), g in dele.groupby(["dataset", "pipeline", "photons"]):
        g = g.sort_values("frac_deleted")
        audc_ok &= abs(xai.area_under_deletion(g.frac_deleted, g.accuracy) - g.audc.iloc[0]) < 1e-9
        audc_ok &= g.audc.nunique() == 1
        if labels:
            acc = float((preds_for(ds, pid, ph)[:500] == labels[ds][:500]).mean())
            d = abs(acc - float(g.accuracy.iloc[0]))
            worst = max(worst, d)
            base_ok &= d <= 0.01
    check("area under the deletion curve recomputes from the rows", audc_ok)
    if labels:
        check("0% deletion accuracy matches preds.npz on the same 500 images (within 1 point)", base_ok,
              f"max difference {worst * 100:.2f} pts")

    # ---- maps and Fig 6
    cams = np.load(REPO / "results" / "xai_cams.npz")
    ok, n = True, 0
    for ds in PIPES:
        hw = 32 if ds == "cifar10g" else 28
        ok &= cams[f"{ds}_input"].shape == (8, 16, hw, hw)
        for p in PIPES[ds]:
            c = cams[f"{ds}_{p}_cam"]
            ok &= c.shape == (8, 16, hw, hw) and bool((c >= 0).all()) and cams[f"{ds}_{p}_pred"].shape == (8, 16)
            n += 1
    check("results/xai_cams.npz: maps for every dataset and pipeline (8 levels x 16 images)", ok, f"{n} pipelines")
    figs = [REPO / "results" / "figures" / f"fig6_xai_{ds}.png" for ds in PIPES]
    check("Fig 6 produced for all datasets", all(f.exists() and f.stat().st_size > 10_000 for f in figs),
          ", ".join(f.name for f in figs))

    # ---- frozen retina
    ret = load_yaml(REPO / "configs" / "retina.yaml")
    same = ret.get("status") == "FROZEN"
    for ds in PIPES:
        for p in PIPES[ds]:
            rc = load_yaml(REPO / "runs" / f"{ds}_{p}_s0" / "config.yaml").get("retina", {})
            same &= all(rc.get(k) == ret.get(k) for k in RETINA_KEYS)
    check("configs/retina.yaml FROZEN and equal to the runs' retina values", same)

    failed = [r for r in results if not r[1]]
    print(f"\nRESULT: {'PASS' if not failed else 'FAIL'} ({len(results) - len(failed)}/{len(results)} checks)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

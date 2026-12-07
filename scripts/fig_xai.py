"""Fig 6: Grad-CAM grid per dataset (rows = pipelines, columns = the 8 light levels).

    python scripts/fig_xai.py [--image-pos 0]

Reads only committed files: ``results/xai_cams.npz`` (from ``scripts/run_xai.py cams``) and
``results/xai_precision.csv``. Each cell shows the globally normalized input of one fixed XAI image
(``configs/xai_images.yaml``, position ``--image-pos``) at that light level with the pipeline's
Grad-CAM (true class) on top, scaled to its own maximum, and the pipeline's prediction for that
image. For MNIST and F-MNIST each cell also prints the attribution precision and lift over the first
1,000 test images (the image-level map is an example; the numbers are the measurement).
Writes ``results/figures/fig6_xai_{dataset}.png``. CPU only.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASETS = ("mnist", "fmnist", "cifar10g")
TITLES = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10g": "CIFAR-10 (grayscale)"}
ROW_LABELS = {
    "P1": "P1 SNN rate", "P2": "P2 SNN latency", "P3": "P3 SNN DoG", "P4": "P4 SNN retina",
    "P5": "P5 CNN", "P6": "P6 CNN retina", "P7": "P7 SNN adapt",
}


def photons_label(p: float) -> str:
    return "clean" if math.isinf(p) else f"{int(p)} ph"


def make_figure(ds: str, cams: np.lib.npyio.NpzFile, prec: pd.DataFrame | None, pos: int, out: Path) -> Path:
    photons = cams["photons"]
    pids = sorted({k.split("_")[1] for k in cams.files if k.startswith(f"{ds}_P") and k.endswith("_cam")})
    label = int(cams[f"{ds}_labels"][pos])
    idx = int(cams[f"{ds}_idx"][pos])
    inp = cams[f"{ds}_input"][:, pos].astype(np.float32)               # [8, H, W]
    nr, nc = len(pids), len(photons)
    fig, axes = plt.subplots(nr, nc, figsize=(1.35 * nc + 1.0, 1.3 * nr + 0.9), squeeze=False)
    for r, pid in enumerate(pids):
        cam = cams[f"{ds}_{pid}_cam"][:, pos].astype(np.float32)
        pred = cams[f"{ds}_{pid}_pred"][:, pos]
        for c, p in enumerate(photons):
            ax = axes[r, c]
            ax.imshow(inp[c], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            m = float(cam[c].max())
            if m > 0:
                ax.imshow(cam[c] / m, cmap="jet", alpha=0.45, vmin=0, vmax=1, interpolation="bilinear")
            else:
                ax.text(0.5, 0.5, "CAM = 0", transform=ax.transAxes, ha="center", va="center",
                        fontsize=6.5, color="white")
            ok = int(pred[c]) == label
            ax.text(0.03, 0.97, f"pred {int(pred[c])}", transform=ax.transAxes, ha="left", va="top",
                    fontsize=6, color="white", bbox=dict(boxstyle="square,pad=0.15", lw=0,
                                                          fc="#1a7f37" if ok else "#b42318"))
            if prec is not None:
                row = prec[(prec.pipeline == pid) & (prec.photons == ("inf" if math.isinf(p) else str(int(p))))]
                if len(row):
                    pr, lf = float(row.precision.iloc[0]), float(row.lift.iloc[0])
                    ax.text(0.5, 0.02, f"{pr:.2f} (x{lf:.2f})", transform=ax.transAxes, ha="center", va="bottom",
                            fontsize=6, color="black", bbox=dict(boxstyle="square,pad=0.15", lw=0, fc="white", alpha=0.85))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(photons_label(float(p)), fontsize=8)
            if c == 0:
                ax.set_ylabel(ROW_LABELS.get(pid, pid), fontsize=7.5)
    note = ("cell text: attribution precision over the first 1,000 test images (lift over mask area)"
            if prec is not None else "attribution precision not computed for CIFAR (no object mask)")
    fig.suptitle(f"Fig 6 - Grad-CAM (true class) as light drops: {TITLES[ds]}, test image {idx} "
                 f"(class {label}); seed-0 models\n{note}", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / f"fig6_xai_{ds}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image-pos", type=int, default=0, help="position in configs/xai_images.yaml (0-15)")
    ap.add_argument("--cams", default=str(REPO / "results" / "xai_cams.npz"))
    ap.add_argument("--precision", default=str(REPO / "results" / "xai_precision.csv"))
    ap.add_argument("--out", default=str(REPO / "results" / "figures"))
    args = ap.parse_args(argv)
    cams = np.load(args.cams)
    prec_all = pd.read_csv(args.precision, dtype={"photons": str}) if Path(args.precision).exists() else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        if f"{ds}_idx" not in cams.files:
            print(f"{ds}: no maps in {args.cams}, skipped")
            continue
        prec = None
        if prec_all is not None and ds in set(prec_all.dataset):
            prec = prec_all[prec_all.dataset == ds]
        print(f"wrote {make_figure(ds, cams, prec, args.image_pos, out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Fig 2: the retina front end, bright vs dark (plan Phase 3).

  python scripts/fig_retina.py

Writes results/figures/fig2_retina_frontend.png. For one F-MNIST and one CIFAR-10 (gray) test image,
columns = input (global normalization), ON, OFF (DoG of the input, P3 front end), adapted (local
adaptation, P7 front end), adapted + ON/OFF (P4/P6 front end, shown as ON - OFF); rows = 1000 vs 3
photons. Uses the frozen configs/retina.yaml and the deterministic test-set noise (sigma_read 0).
Also prints the mean and contrast (std) of the adapted image at both light levels (Exit Gate check).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import get_dataset_numpy  # noqa: E402
from src.pipelines import build_frontend  # noqa: E402
from src.utils import CONFIG_DIR, RESULTS_DIR, load_yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_lowlight import EXAMPLE_CLASS, LABELS, counts_at, find_index  # noqa: E402

DATASETS = ["fmnist", "cifar10g"]
LEVELS = [1000, 3]
COLS = ["input (global)", "ON", "OFF", "adapted (local)", "adapted + ON/OFF\n(ON − OFF)"]


def panels(ds: str, counts, photons: float, rcfg) -> list:
    x = build_frontend("P1", ds, rcfg)(counts, photons)[0]
    onoff = build_frontend("P3", ds, rcfg)(counts, photons)[0]
    xa = build_frontend("P7", ds, rcfg)(counts, photons)[0]
    aoo = build_frontend("P4", ds, rcfg)(counts, photons)[0]
    return [x[0], onoff[0], onoff[1], xa[0], aoo[0] - aoo[1]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS_DIR / "figures"))
    a = ap.parse_args()
    rcfg = load_yaml(CONFIG_DIR / "retina.yaml")
    if rcfg.get("status") != "FROZEN":
        print("configs/retina.yaml is not FROZEN; run scripts/tune_retina.py first")
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = [(ds, p) for ds in DATASETS for p in LEVELS]
    fig, axes = plt.subplots(len(rows), len(COLS), figsize=(1.9 * len(COLS), 1.95 * len(rows) + 0.6),
                             squeeze=False)
    for i, (ds, p) in enumerate(rows):
        images, labels = get_dataset_numpy(ds, "test")
        idx = find_index(labels, EXAMPLE_CLASS[ds])
        ims = panels(ds, counts_at(images, ds, p, idx), p, rcfg)
        xa = ims[3]
        print(f"{ds:8s} {p:5d} ph  input mean {float(ims[0].mean()):.3f} std {float(ims[0].std()):.3f} | "
              f"adapted mean {float(xa.mean()):.3f} std {float(xa.std()):.3f}")
        for j, im in enumerate(ims):
            ax = axes[i, j]
            if j == 4:
                ax.imshow(im.numpy(), cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            else:
                ax.imshow(im.numpy(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(COLS[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{LABELS[ds]}\n{p} photons", fontsize=9)
    fig.suptitle("Retina front end: ON/OFF centre-surround and local light adaptation, bright vs dark "
                 f"(σc={rcfg['sigma_c']}, σa={rcfg['sigma_a']}, eps_rel={rcfg['eps_rel']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_retina_frontend.png", dpi=200)
    plt.close(fig)
    print("wrote", out / "fig2_retina_frontend.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

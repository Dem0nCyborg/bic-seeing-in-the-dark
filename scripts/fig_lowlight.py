"""Fig 1: example test images at every light level (plan Phase 1).

  python scripts/fig_lowlight.py

Writes
  results/figures/fig1_lowlight_examples.png     rows = datasets, columns = 8 light levels (global norm)
  results/figures/fig1_supp_fixed_vs_global.png  one image, rows = fixed / global exposure
                                                 (Phase 3 adds a local-adaptation row)
Uses the deterministic test-set noise (sigma_read = 0), so the figure is identical on every machine.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import get_dataset_numpy  # noqa: E402
from src.lowlight import PHOTONS, clean_counts, noise_rng, normalize, simulate  # noqa: E402
from src.utils import DATASETS, RESULTS_DIR  # noqa: E402

LABELS = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10g": "CIFAR-10 (gray)"}
# Fixed example test indices (first test image of a chosen class, see find_index)
EXAMPLE_CLASS = {"mnist": 3, "fmnist": 9, "cifar10g": 1}  # digit 3, ankle boot, automobile


def find_index(labels, cls: int) -> int:
    return int((labels == cls).nonzero()[0][0])


def level_name(p: float) -> str:
    return "clean" if math.isinf(p) else f"{int(p)} ph"


def counts_at(images, ds: str, p: float, idx: int):
    """Counts for test image ``idx`` exactly as the evaluation sees them (whole-split RNG stream)."""
    if math.isinf(p):
        return clean_counts(images[idx:idx + 1])
    return simulate(images, p, 0, noise_rng(ds, "test", p, 0))[idx:idx + 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--out", default=str(RESULTS_DIR / "figures"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = {ds: get_dataset_numpy(ds, "test") for ds in args.datasets}
    idx = {ds: find_index(data[ds][1], EXAMPLE_CLASS[ds]) for ds in args.datasets}
    cache = {(ds, p): counts_at(data[ds][0], ds, p, idx[ds]) for ds in args.datasets for p in PHOTONS}

    # --- main grid: datasets x light levels, global normalization
    n_r, n_c = len(args.datasets), len(PHOTONS)
    fig, axes = plt.subplots(n_r, n_c, figsize=(1.6 * n_c, 1.75 * n_r + 0.4), squeeze=False)
    for i, ds in enumerate(args.datasets):
        for j, p in enumerate(PHOTONS):
            ax = axes[i, j]
            x = normalize(cache[(ds, p)], p, "global")[0, 0].numpy()
            ax.imshow(x, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(level_name(p), fontsize=10)
            if j == 0:
                ax.set_ylabel(LABELS[ds], fontsize=9)
    fig.suptitle("Simulated low light (photons per white pixel), global normalization", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_lowlight_examples.png", dpi=200)
    plt.close(fig)

    # --- supplementary: fixed vs global exposure for one image
    ds = "fmnist" if "fmnist" in args.datasets else args.datasets[0]
    modes = ["fixed", "global"]
    fig, axes = plt.subplots(len(modes), n_c, figsize=(1.6 * n_c, 1.75 * len(modes) + 0.4), squeeze=False)
    for i, mode in enumerate(modes):
        for j, p in enumerate(PHOTONS):
            ax = axes[i, j]
            x = normalize(cache[(ds, p)], p, mode)[0, 0].numpy()
            ax.imshow(x, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.set_title(level_name(p), fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{mode} exposure", fontsize=9)
    fig.suptitle(f"{LABELS[ds]}: fixed vs global exposure", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_supp_fixed_vs_global.png", dpi=200)
    plt.close(fig)
    print("wrote", out / "fig1_lowlight_examples.png")
    print("wrote", out / "fig1_supp_fixed_vs_global.png")


if __name__ == "__main__":
    main()

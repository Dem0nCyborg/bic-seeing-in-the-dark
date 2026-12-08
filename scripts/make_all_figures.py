"""Regenerate every final figure and table from committed files (plan Phase 7). CPU only.

    python scripts/make_all_figures.py            # everything (needs the dataset download, see README)
    python scripts/make_all_figures.py --no-data  # only what needs no dataset (keeps the committed
                                                  # statistics CSVs; skips Figs 1-2 and the bootstrap)

Steps, in order:
  1. Fig 1  scripts/fig_lowlight.py   -> fig1_lowlight_examples.png, fig1_supp_fixed_vs_global.png   [data]
  2. Fig 2  scripts/fig_retina.py     -> fig2_retina_frontend.png                                     [data]
  3. Stats  python -m src.analysis    -> results/robustness_runs.csv, summary_robustness.csv,
                                         stats_comparisons.csv (paired bootstrap needs the test labels) [data]
  4. Figs 3-5, Fig 4 tables, appendix  scripts/fig_results.py   (CSV only)
  5. Fig 6  scripts/fig_xai.py        (results/xai_cams.npz + xai_precision.csv only)
Inputs: results/metrics_all.csv, runs/*/preds.npz, results/xai_*.{csv,npz}, configs/. Outputs go to results/
and results/figures/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIRS = ("MNIST", "FashionMNIST", "cifar-10-batches-py")


def data_present() -> bool:
    return all((REPO / "data" / d).is_dir() for d in DATA_DIRS)


def run(label: str, cmd: list[str]) -> float:
    t = time.time()
    print(f"== {label}: {' '.join(cmd[1:])}", flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)
    dt = time.time() - t
    print(f"   done in {dt:.1f} s", flush=True)
    return dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-data", action="store_true",
                    help="skip the steps that need the dataset download (Figs 1-2, bootstrap statistics)")
    a = ap.parse_args(argv)
    py = sys.executable
    if not a.no_data and not data_present():
        print("Datasets not found in data/. Download them once with\n"
              "  python -c \"from src.data import download_all; download_all()\"\n"
              "or run with --no-data to rebuild only the CSV-based figures and tables.", file=sys.stderr)
        return 2
    t0 = time.time()
    steps = []
    if not a.no_data:
        steps += [("Fig 1", [py, "scripts/fig_lowlight.py"]),
                  ("Fig 2", [py, "scripts/fig_retina.py"]),
                  ("Statistics", [py, "-m", "src.analysis"])]
    steps += [("Figs 3-5, Fig 4 tables, appendix", [py, "scripts/fig_results.py"]),
              ("Fig 6", [py, "scripts/fig_xai.py"])]
    for label, cmd in steps:
        run(label, cmd)
    print(f"all figures and tables regenerated in {time.time() - t0:.1f} s"
          + (" (no-data mode: Figs 1-2 and statistics CSVs not rebuilt)" if a.no_data else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

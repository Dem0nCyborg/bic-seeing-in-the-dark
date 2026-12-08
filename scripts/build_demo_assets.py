"""Build the live-demo assets (plan Phase 8): demo/assets/samples.npz and demo/assets/featured.json.

    python scripts/build_demo_assets.py            # needs the dataset downloads in data/

samples.npz, per dataset ``{ds}`` (100 test images):
  ``{ds}_images``   float32 [100,1,H,W] clean images in [0, 1]
  ``{ds}_labels``   int64 [100];  ``{ds}_test_idx`` int64 [100] (index in the official test split)
  ``{ds}_counts_p{photons}_r{sigma_read}`` the exact noisy photon counts the evaluation used for these
      images (``lowlight.get_lowlight``), uint16 for sigma_read 0 (integers), float32 for sigma_read 1.
      Clean counts are 1000 * image and are not stored.
The 100 images are the 16 XAI images (configs/xai_images.yaml), the featured examples, and a
class-balanced fill drawn with seed 8; sorted by class, then test index.

featured.json: per dataset, the featured examples, chosen from the seed-0 ``preds.npz`` files and
then re-checked through ``src.inference.run_pipeline`` with exactly the demo's settings (stored
noisy counts, default spike seed), so each one behaves in the app as described:
  retina_wins   P4 right, P1 wrong at <= 10 photons (sigma_read 0, brightest level first; and one
                with read noise, darkest level first)
  cnn_collapse  P1 and P4 right, P5 wrong at <= 10 photons
  standard_wins P1 right, P4 wrong at <= 10 photons (the honest counter-example)
  all_fail      P1, P4, P5 and P6 all wrong, at the brightest level where that happens
For the first three, every shown pipeline is right on the clean image, so the error is caused by
the darkness, not by a hard image.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import lowlight  # noqa: E402
from src.data import get_dataset_numpy  # noqa: E402
from src.evaluate import photons_label, preds_key  # noqa: E402
from src.inference import load_pipeline, run_pipeline  # noqa: E402
from src.pipelines import get_pipeline  # noqa: E402
from src.utils import CONFIG_DIR, REPO_ROOT, RUNS_DIR  # noqa: E402

DATASETS = ("mnist", "fmnist", "cifar10g")
SHOWN = ("P1", "P4", "P5", "P6")
N_SAMPLES = 100
FILL_SEED = 8
DIM = (10, 3, 1)
ASSETS = REPO_ROOT / "demo" / "assets"


def counts_key(ds: str, photons: float, sigma_read: int) -> str:
    return f"{ds}_counts_p{photons_label(photons)}_r{int(sigma_read)}"


def load_preds(ds: str) -> dict[str, np.lib.npyio.NpzFile]:
    return {p: np.load(RUNS_DIR / f"{ds}_{p}_s0" / "preds.npz") for p in SHOWN}


def correct(preds, labels, pid: str, photons: float, r: int) -> np.ndarray:
    norm = get_pipeline(pid)["norm"]
    return preds[pid][preds_key(photons, r, norm)].astype(np.int64) == labels


def verify(pipes, image, label: int, counts, photons: float, r: int) -> dict[str, int]:
    """Predictions of the shown pipelines through the demo path (stored counts, default seed)."""
    return {p: run_pipeline(pipes[p], image, photons, r, counts=counts, with_cam=False)["pred"] for p in SHOWN}


def pick_featured(ds: str, images, labels, pipes, noisy) -> list[dict]:
    preds = load_preds(ds)
    ok = {(p, ph, r): correct(preds, labels, p, ph, r) for p in SHOWN for ph, r in lowlight.all_levels()}
    clean_ok = np.logical_and.reduce([ok[(p, math.inf, 0)] for p in ("P1", "P4", "P5")])

    def first(mask, ph, r, want):
        for i in np.flatnonzero(mask):
            got = verify(pipes, images[i], int(labels[i]), noisy[(ph, r)][i], ph, r)
            if all((got[p] == labels[i]) == v for p, v in want.items()):
                return int(i), got
        return None, None

    rules = [
        ("retina_wins", [(ph, 0) for ph in DIM], {"P4": True, "P1": False}, True),
        ("retina_wins", [(ph, 1) for ph in reversed(DIM)], {"P4": True, "P1": False}, True),
        ("cnn_collapse", [(ph, 0) for ph in DIM], {"P1": True, "P4": True, "P5": False}, True),
        ("standard_wins", [(ph, 0) for ph in DIM], {"P1": True, "P4": False}, True),
        ("all_fail", list(lowlight.all_levels()), {p: False for p in SHOWN}, False),
    ]
    out, used = [], set()
    for kind, levels, want, need_clean in rules:
        for ph, r in levels:
            mask = np.logical_and.reduce([ok[(p, ph, r)] == v for p, v in want.items()])
            if need_clean:
                mask &= clean_ok
            mask[list(used)] = False
            i, got = first(mask, ph, r, want)
            if i is not None:
                used.add(i)
                out.append({"kind": kind, "test_index": i, "label": int(labels[i]),
                            "photons": photons_label(ph), "sigma_read": r, "preds": got})
                break
    return out


def pick_samples(labels, must: list[int]) -> list[int]:
    chosen = list(dict.fromkeys(must))
    rng = np.random.default_rng(FILL_SEED)
    perm = rng.permutation(len(labels))
    per_class = N_SAMPLES // 10
    for c in range(10):
        have = sum(labels[i] == c for i in chosen)
        for i in perm:
            if have >= per_class:
                break
            if labels[i] == c and i not in chosen:
                chosen.append(int(i))
                have += 1
    for i in perm:
        if len(chosen) >= N_SAMPLES:
            break
        if i not in chosen:
            chosen.append(int(i))
    extra = [i for i in chosen if i not in must]
    while len(chosen) > N_SAMPLES and extra:
        chosen.remove(extra.pop())
    return sorted(chosen, key=lambda i: (int(labels[i]), i))


def build(out_dir: Path = ASSETS, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    xai = yaml.safe_load(open(CONFIG_DIR / "xai_images.yaml"))["indices"]
    arrays: dict[str, np.ndarray] = {}
    featured: dict[str, list] = {}
    for ds in DATASETS:
        images, labels = get_dataset_numpy(ds, "test")
        labels = labels.astype(np.int64)
        pipes = {p: load_pipeline(ds, p) for p in SHOWN}
        noisy = {}
        for ph, r in lowlight.all_levels():
            if not math.isinf(ph):
                noisy[(ph, r)] = lowlight.get_lowlight(ds, "test", ph, r)[0]
        noisy[(math.inf, 0)] = lowlight.clean_counts(images)
        feats = pick_featured(ds, images, labels, pipes, noisy)
        idx = pick_samples(labels, list(xai[ds]) + [f["test_index"] for f in feats])
        pos = {t: k for k, t in enumerate(idx)}
        for f in feats:
            f["sample"] = pos[f["test_index"]]
        featured[ds] = feats
        sel = np.asarray(idx, dtype=np.int64)
        arrays[f"{ds}_images"] = images[sel].astype(np.float32)
        arrays[f"{ds}_labels"] = labels[sel]
        arrays[f"{ds}_test_idx"] = sel
        for (ph, r), c in noisy.items():
            if math.isinf(ph):
                continue
            a = c.numpy()[sel]
            arrays[counts_key(ds, ph, r)] = a.astype(np.uint16) if r == 0 else a.astype(np.float32)
        log(f"{ds}: {len(sel)} samples; featured: " +
            ", ".join(f"{f['kind']}@{f['photons']}ph r{f['sigma_read']} (test {f['test_index']})" for f in feats))
    np.savez_compressed(out_dir / "samples.npz", **arrays)
    with open(out_dir / "featured.json", "w") as fh:
        json.dump(featured, fh, indent=1)
        fh.write("\n")
    log(f"wrote {out_dir / 'samples.npz'} ({(out_dir / 'samples.npz').stat().st_size / 1e6:.1f} MB) "
        f"and {out_dir / 'featured.json'}")
    return featured


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ASSETS))
    args = ap.parse_args(argv)
    build(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

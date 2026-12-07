"""Phase 6 experiments: XAI image selection, attribution precision, deletion curves, Fig 6 maps.

    python scripts/run_xai.py images      -> configs/xai_images.yaml (16 stratified test indices, seed 123)
    python scripts/run_xai.py precision   -> results/xai_precision.csv (MNIST, F-MNIST; 1,000 images; 8 levels)
    python scripts/run_xai.py deletion    -> results/deletion.csv (all datasets; 500 images; levels per track)
    python scripts/run_xai.py cams        -> results/xai_cams.npz (Grad-CAM of the XAI images, for Fig 6)
    python scripts/run_xai.py all

Seed-0 models, sigma_read 0, native normalization, target = true class. Rate spikes use the
evaluation generator (CPU, seed 7, reset per pass) and are drawn in blocks of 500 images exactly as
in ``src.evaluate``, so predictions match ``preds.npz``; Grad-CAM itself runs in smaller chunks to
save memory. The XAI-image maps use the single-image ``gradcam`` (as the demo will), with the
generator reset to seed 7 for every image and level. Needs the dataset download; runs on CPU.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src import lowlight  # noqa: E402
from src.data import get_dataset_numpy  # noqa: E402
from src.encoding import encode, eval_generator  # noqa: E402
from src.evaluate import load_run, photons_label, predict, preds_key  # noqa: E402
from src.pipelines import build_frontend, get_pipeline  # noqa: E402
from src.utils import load_yaml, save_yaml, write_csv  # noqa: E402
from src import xai  # noqa: E402

DATASETS = ("mnist", "fmnist", "cifar10g")
PRECISION_DATASETS = ("mnist", "fmnist")
PIPELINES_BY_DATASET = {
    "mnist": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
    "fmnist": ["P1", "P2", "P3", "P4", "P5", "P6", "P7"],
    "cifar10g": ["P1", "P3", "P4", "P5", "P6"],      # compressed track (plan §1.3)
}
DELETION_LEVELS = {"compressed": [math.inf, 3], "standard": [math.inf, 30, 3]}   # plan §1.3
N_PRECISION = 1000
N_DELETION = 500
BLOCK = 500          # spike-drawing block = evaluation batch size (base.yaml)
SEED = 0

PRECISION_COLUMNS = ["dataset", "pipeline", "model", "seed", "photons", "sigma_read", "norm_eval",
                     "n_images", "n_valid", "accuracy", "precision", "mask_fraction", "lift",
                     "pred_agreement"]
DELETION_COLUMNS = ["dataset", "pipeline", "model", "seed", "photons", "sigma_read", "norm_eval",
                    "n_images", "frac_deleted", "accuracy", "audc"]

XAI_YAML = REPO / "configs" / "xai_images.yaml"
RESULTS = REPO / "results"


def chunk_size(dataset: str, model_type: str) -> int:
    if model_type == "cnn":
        return BLOCK
    return 50 if dataset == "cifar10g" else 125


def release_memory() -> None:
    """Free unused memory after a pass (keeps long CPU runs within a few GB on Linux)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def load_seed0(runs_dir: Path, dataset: str, pid: str):
    cfg, model = load_run(runs_dir / f"{dataset}_{pid}_s{SEED}", "cpu")
    spec = get_pipeline(pid)
    fe = build_frontend(pid, dataset, cfg.get("retina"))
    return cfg, model, spec, fe


def _slice(inp: torch.Tensor, model_type: str, s: int, e: int) -> torch.Tensor:
    return inp[:, s:e] if model_type == "snn" else inp[s:e]


def cam_pass(model, spec, fe, counts, labels, photons, T, chunk):
    """Grad-CAM (true class) and predictions for every image: (cam [N,H,W], preds [N])."""
    mt, enc = spec["model"], spec["encoding"]
    g = eval_generator()
    cams, preds = [], []
    for start in range(0, counts.shape[0], BLOCK):
        c, y = counts[start:start + BLOCK], labels[start:start + BLOCK]
        x = fe(c, photons)
        inp = encode(x, enc, T, g) if mt == "snn" else x
        for s in range(0, c.shape[0], chunk):
            cam, out = xai.gradcam_with_output(model, mt, _slice(inp, mt, s, s + chunk), y[s:s + chunk])
            cams.append(cam)
            preds.append(predict(mt, out))
    return torch.cat(cams), torch.cat(preds)


@torch.no_grad()
def pred_pass(model, spec, fe, counts, photons, T, chunk):
    mt, enc = spec["model"], spec["encoding"]
    g = eval_generator()
    preds = []
    for start in range(0, counts.shape[0], BLOCK):
        x = fe(counts[start:start + BLOCK], photons)
        inp = encode(x, enc, T, g) if mt == "snn" else x
        for s in range(0, x.shape[0], chunk):
            preds.append(predict(mt, model(_slice(inp, mt, s, s + chunk))))
    return torch.cat(preds)


def agreement(runs_dir: Path, dataset: str, pid: str, photons: float, norm: str, preds: torch.Tensor) -> float:
    ref = np.load(runs_dir / f"{dataset}_{pid}_s{SEED}" / "preds.npz")[preds_key(photons, 0, norm)]
    return float((ref[: len(preds)].astype(np.int64) == preds.numpy()).mean())


# --------------------------------------------------------------------------- tasks
def task_images(args) -> None:
    out = {"status": "FROZEN", "selection_seed": xai.XAI_SEED, "per_dataset": xai.XAI_PER_DATASET,
           "rule": "per class n//10 images, +1 for the first n%10 classes of a seeded permutation; "
                   "drawn without replacement from the test split; sorted ascending",
           "indices": {}, "labels": {}}
    for ds in DATASETS:
        _, labels = get_dataset_numpy(ds, "test")
        idx = xai.select_xai_indices(labels)
        out["indices"][ds] = idx
        out["labels"][ds] = [int(labels[i]) for i in idx]
        print(f"{ds}: {idx}")
    save_yaml(out, XAI_YAML)
    print(f"wrote {XAI_YAML}")


def task_precision(args) -> None:
    rows = []
    runs_dir = Path(args.runs_dir)
    for ds in args.datasets:
        if ds not in PRECISION_DATASETS:
            print(f"{ds}: no attribution precision (plan: MNIST and F-MNIST only)")
            continue
        images, _ = get_dataset_numpy(ds, "test")
        mask = xai.object_mask(torch.from_numpy(images[: args.n]))
        mfrac = xai.mask_fraction(mask)
        for pid in args.pipelines or PIPELINES_BY_DATASET[ds]:
            cfg, model, spec, fe = load_seed0(runs_dir, ds, pid)
            T = int(cfg["encoding"]["T"])
            t0 = time.perf_counter()
            for p in lowlight.PHOTONS:
                counts, labels = lowlight.get_lowlight(ds, "test", p, 0)
                counts, labels = counts[: args.n], labels[: args.n]
                cam, preds = cam_pass(model, spec, fe, counts, labels, p, T, chunk_size(ds, spec["model"]))
                summ = xai.precision_summary(xai.attribution_precision(cam, mask), mfrac)
                rows.append({
                    "dataset": ds, "pipeline": pid, "model": spec["model"], "seed": SEED,
                    "photons": photons_label(p), "sigma_read": 0, "norm_eval": spec["norm"],
                    "n_images": int(counts.shape[0]), "n_valid": summ["n_valid"],
                    "accuracy": float((preds == labels).double().mean()),
                    "precision": summ["precision"], "mask_fraction": summ["mask_fraction"], "lift": summ["lift"],
                    "pred_agreement": agreement(runs_dir, ds, pid, p, spec["norm"], preds),
                })
                r = rows[-1]
                print(f"{ds} {pid} {r['photons']:>4s}: acc {r['accuracy']:.3f} prec {r['precision']:.3f} "
                      f"lift {r['lift']:.2f} valid {r['n_valid']} agree {r['pred_agreement']:.4f}", flush=True)
                del cam, preds, counts, labels
                release_memory()
            print(f"  {ds} {pid}: {time.perf_counter() - t0:.0f} s", flush=True)
    path = Path(args.out_dir) / "xai_precision.csv"
    write_csv(path, rows, PRECISION_COLUMNS)
    print(f"wrote {len(rows)} rows to {path}")


def task_deletion(args) -> None:
    rows = []
    runs_dir = Path(args.runs_dir)
    track = load_yaml(REPO / "configs" / "base.yaml")["track"]
    levels = DELETION_LEVELS[track]
    for ds in args.datasets:
        for pid in args.pipelines or PIPELINES_BY_DATASET[ds]:
            cfg, model, spec, fe = load_seed0(runs_dir, ds, pid)
            T = int(cfg["encoding"]["T"])
            chunk = chunk_size(ds, spec["model"])
            t0 = time.perf_counter()
            for p in levels:
                counts, labels = lowlight.get_lowlight(ds, "test", p, 0)
                counts, labels = counts[: args.n], labels[: args.n]
                cam, preds0 = cam_pass(model, spec, fe, counts, labels, p, T, chunk)
                accs = []
                for f in xai.DELETION_FRACTIONS:
                    preds = preds0 if f == 0 else pred_pass(model, spec, fe, xai.delete_top(counts, cam, f), p, T, chunk)
                    accs.append(float((preds == labels).double().mean()))
                audc = xai.area_under_deletion(xai.DELETION_FRACTIONS, accs)
                for f, a in zip(xai.DELETION_FRACTIONS, accs):
                    rows.append({"dataset": ds, "pipeline": pid, "model": spec["model"], "seed": SEED,
                                 "photons": photons_label(p), "sigma_read": 0, "norm_eval": spec["norm"],
                                 "n_images": int(counts.shape[0]), "frac_deleted": f, "accuracy": a, "audc": audc})
                print(f"{ds} {pid} {photons_label(p):>4s}: " + " ".join(f"{a:.3f}" for a in accs)
                      + f"  audc {audc:.3f}", flush=True)
                del cam, preds0, counts, labels
                release_memory()
            print(f"  {ds} {pid}: {time.perf_counter() - t0:.0f} s", flush=True)
    path = Path(args.out_dir) / "deletion.csv"
    write_csv(path, rows, DELETION_COLUMNS)
    print(f"wrote {len(rows)} rows to {path}")


def task_cams(args) -> None:
    sel = load_yaml(XAI_YAML)
    if sel.get("status") != "FROZEN":
        raise SystemExit("configs/xai_images.yaml is not filled in; run the 'images' task first")
    runs_dir = Path(args.runs_dir)
    out: dict[str, np.ndarray] = {"photons": np.array([float(p) for p in lowlight.PHOTONS])}
    for ds in args.datasets:
        idx = np.asarray(sel["indices"][ds], dtype=np.int64)
        images, labels = get_dataset_numpy(ds, "test")
        out[f"{ds}_idx"] = idx
        out[f"{ds}_labels"] = labels[idx].astype(np.int8)
        out[f"{ds}_clean"] = images[idx, 0].astype(np.float16)
        level_counts = [lowlight.get_lowlight(ds, "test", p, 0)[0][idx] for p in lowlight.PHOTONS]
        out[f"{ds}_input"] = np.stack([lowlight.normalize(c, p, "global")[:, 0].numpy()
                                       for c, p in zip(level_counts, lowlight.PHOTONS)]).astype(np.float16)
        for pid in args.pipelines or PIPELINES_BY_DATASET[ds]:
            cfg, model, spec, fe = load_seed0(runs_dir, ds, pid)
            T, mt = int(cfg["encoding"]["T"]), spec["model"]
            cams = np.zeros((len(lowlight.PHOTONS), len(idx)) + images.shape[-2:], dtype=np.float32)
            preds = np.zeros((len(lowlight.PHOTONS), len(idx)), dtype=np.int8)
            for li, (c_all, p) in enumerate(zip(level_counts, lowlight.PHOTONS)):
                for j in range(len(idx)):
                    x = fe(c_all[j:j + 1], p)[0]                       # [C,H,W]
                    inp = encode(x.unsqueeze(0), spec["encoding"], T, eval_generator())[:, 0] if mt == "snn" else x
                    cams[li, j] = xai.gradcam(model, mt, inp, int(labels[idx[j]])).numpy()
                    with torch.no_grad():
                        o = model(inp.unsqueeze(1) if mt == "snn" else inp.unsqueeze(0))
                    preds[li, j] = int(predict(mt, o)[0])
            out[f"{ds}_{pid}_cam"] = cams.astype(np.float16)
            out[f"{ds}_{pid}_pred"] = preds
            print(f"{ds} {pid}: done", flush=True)
            release_memory()
    path = Path(args.out_dir) / "xai_cams.npz"
    np.savez_compressed(path, **out)
    print(f"wrote {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=["images", "precision", "deletion", "cams", "all"])
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--pipelines", nargs="+", default=None, help="default: all seed-0 pipelines of the dataset")
    ap.add_argument("--n", type=int, default=None, help="number of test images (default 1000 / 500)")
    ap.add_argument("--runs-dir", default=str(REPO / "runs"))
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    tasks = ["images", "precision", "deletion", "cams"] if args.task == "all" else [args.task]
    n_user = args.n
    for t in tasks:
        args.n = n_user or (N_PRECISION if t == "precision" else N_DELETION)
        {"images": task_images, "precision": task_precision, "deletion": task_deletion, "cams": task_cams}[t](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

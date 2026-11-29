"""Tune, then freeze, the retina front end (plan Phase 3).

  python scripts/tune_retina.py [--device cpu] [--epochs 3]

Tuning (Fashion-MNIST validation, CNN proxy, 3 epochs, seed 0, trained on the clean training split;
score = mean validation accuracy over photons {inf, 100, 10, 3}, sigma_read 0):
  1. DoG: sigma_c in {0.7, 1.0, 1.4} with a P3-style front end (global + DoG) -> best sigma_c.
  2. Adaptation: sigma_a in {4, 6} x eps_rel in {0.01, 0.03, 0.1} with a P6-style front end
     (local + DoG, chosen sigma_c) -> best pair.
  3. Ties (within 0.2 points of the best score): smaller sigma_c; larger sigma_a, then larger eps_rel.
The gains used during tuning are computed for each grid point with the same rule as the final gains
(99th percentile over the first 5,000 clean F-MNIST training images).

Then the per-dataset gains g and c_adapt are computed for mnist, fmnist and cifar10g with the chosen
values (CIFAR sigmas x 32/28), and configs/retina.yaml is written with status FROZEN.

Writes results/tuning_retina.csv (9 rows) and configs/retina.yaml.
The proxy models are trained in memory only (nothing is written to runs/).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from src import lowlight, retina  # noqa: E402
from src.data import get_dataset  # noqa: E402
from src.evaluate import device_name, evaluate_counts, resolve_device  # noqa: E402
from src.models import build_model  # noqa: E402
from src.pipelines import build_frontend  # noqa: E402
from src.train import loss_fn  # noqa: E402
from src.utils import (CONFIG_DIR, DATASETS, RESULTS_DIR, git_hash, load_config, load_yaml,  # noqa: E402
                       set_seed, write_csv)

SIGMA_C_GRID = [0.7, 1.0, 1.4]
SIGMA_A_GRID = [4, 6]
EPS_GRID = [0.01, 0.03, 0.1]
SCORE_PHOTONS = [math.inf, 100, 10, 3]
TIE = 0.002  # 0.2 points
DATASET = "fmnist"
SEED = 0

COLUMNS = ["step", "sigma_c", "sigma_a", "eps_rel", "g", "c_adapt",
           "val_acc_inf", "val_acc_100", "val_acc_10", "val_acc_3", "score", "selected",
           "epochs", "train_time_s", "device", "git_commit"]


def gain_images(dataset: str) -> torch.Tensor:
    """First 5,000 clean training images (plan §2.2: gains from 5,000 clean training images)."""
    x, _ = get_dataset(dataset, "train")
    return x[:retina.N_GAIN_IMAGES]


def compute_gains(dataset: str, sigma_c: float, sigma_a: float | None, eps_rel: float | None,
                  x5000: torch.Tensor | None = None) -> dict:
    """g (from the clean image x = I) and c_adapt (from the clean counts 1000*I) for one dataset.

    ``sigma_c`` and ``sigma_a`` are the 28x28 values; CIFAR scaling is applied here."""
    scale = retina.CIFAR_SIGMA_SCALE if dataset == "cifar10g" else 1.0
    x = gain_images(dataset) if x5000 is None else x5000
    out = {"g": retina.gain_g(x, sigma_c * scale)}
    if sigma_a is not None:
        out["c_adapt"] = retina.gain_c_adapt(lowlight.clean_counts(x), sigma_a * scale, eps_rel)
    return out


def retina_cfg(sigma_c, sigma_a, eps_rel, g, c_adapt) -> dict:
    return {"status": "TUNING", "sigma_c": sigma_c, "sigma_s_ratio": 2.0, "sigma_a": sigma_a,
            "eps_rel": eps_rel, "cifar_sigma_scale": retina.CIFAR_SIGMA_SCALE,
            "gains": {DATASET: {"g": g, "c_adapt": c_adapt}}}


def train_proxy(frontend, data, epochs: int, device: torch.device, log=print) -> torch.nn.Module:
    """CNN proxy (2 input channels): Adam lr 1e-3, batch 128, seed 0, ``epochs`` epochs, final model."""
    cfg = load_config(DATASET, "P6")
    bs, lr = int(cfg["training"]["batch_size"]), float(cfg["training"]["lr"])
    xtr, ytr = data["train"]
    xtr, ytr = xtr.to(device), ytr.to(device)
    set_seed(SEED)
    model = build_model("cnn", DATASET, 2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(SEED)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen).to(device)
        tot, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            out = model(frontend(xtr[idx], math.inf))
            loss = loss_fn("cnn", out, ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
        log(f"    epoch {ep}  loss {tot / n:.4f}")
    return model.eval()


def score_model(model, frontend, val, device) -> dict:
    accs = {}
    for p in SCORE_PHOTONS:
        counts, labels = val[p]
        res = evaluate_counts(model, "P6", frontend, counts, labels, p, 25, device, 500)
        accs[p] = res["correct"] / res["n"]
    return accs


def run_point(step, sc, sa, eps, gains, frontend, data, val, epochs, device, commit) -> dict:
    t0 = time.perf_counter()
    model = train_proxy(frontend, data, epochs, device)
    accs = score_model(model, frontend, val, device)
    dt = time.perf_counter() - t0
    score = sum(accs.values()) / len(accs)
    row = {"step": step, "sigma_c": sc, "sigma_a": sa, "eps_rel": eps,
           "g": round(gains["g"], 6), "c_adapt": None if "c_adapt" not in gains else round(gains["c_adapt"], 6),
           "val_acc_inf": accs[math.inf], "val_acc_100": accs[100], "val_acc_10": accs[10], "val_acc_3": accs[3],
           "score": round(score, 6), "selected": 0, "epochs": epochs, "train_time_s": round(dt, 1),
           "device": device_name(device), "git_commit": commit}
    print(f"  {step} sigma_c={sc} sigma_a={sa} eps_rel={eps}: "
          + "  ".join(f"{lowlight_label(p)} {a:.4f}" for p, a in accs.items()) + f"  score {score:.4f}  ({dt:.0f} s)")
    return row


def lowlight_label(p) -> str:
    return "inf" if math.isinf(p) else str(int(p))


def select_dog(rows: list[dict]) -> dict:
    best = max(r["score"] for r in rows)
    tied = [r for r in rows if r["score"] >= best - TIE - 1e-12]
    return min(tied, key=lambda r: r["sigma_c"])


def select_adapt(rows: list[dict]) -> dict:
    best = max(r["score"] for r in rows)
    tied = [r for r in rows if r["score"] >= best - TIE - 1e-12]
    return max(tied, key=lambda r: (r["sigma_a"], r["eps_rel"]))


RETINA_TEMPLATE = """# Retina front end parameters (plan §2.2).
# status: UNTUNED until Phase 3, then FROZEN. After FROZEN, nothing here changes.

status: FROZEN
frozen: "{date}"
tuning:                  # provenance (plan Phase 3); all 9 grid points in results/tuning_retina.csv
  script: scripts/tune_retina.py
  data: "fmnist validation, CNN proxy, {epochs} epochs, seed 0; score = mean val acc at photons inf, 100, 10, 3"
  device: "{device}"
  code_commit: "{commit}"
  score_dog: {score_dog}
  score_adapt: {score_adapt}

# Tuned in Phase 3 on Fashion-MNIST validation data, then frozen for all datasets.
sigma_c: {sigma_c}            # grid {{0.7, 1.0, 1.4}}
sigma_s_ratio: 2.0       # sigma_s = 2 * sigma_c (locked)
sigma_a: {sigma_a}              # grid {{4, 6}}
eps_rel: {eps_rel}           # grid {{0.01, 0.03, 0.1}}

# Locked filter rules
kernel_size_rule: "2*ceil(3*sigma)+1"
padding: reflect
cifar_sigma_scale: 1.1428571428571428   # 32 / 28, multiplies every sigma for cifar10g

# Fixed per-dataset gains, computed in Phase 3 from the first 5,000 clean training images
# (99th percentile rule, plan §2.2). g: 1 / p99 of |DoG * x| on the clean image x = I.
# c_adapt: p99 of a = k / (eps_rel * mean(k) + G_a * k) on the clean counts k = 1000 * I.
gains:
{gains}
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--no-write", action="store_true", help="do not write retina.yaml / the CSV")
    a = ap.parse_args()
    device = resolve_device(a.device)
    commit = git_hash()
    if load_yaml(CONFIG_DIR / "retina.yaml").get("status") == "FROZEN" and not a.no_write:
        print("configs/retina.yaml is already FROZEN; nothing to do (front end must not change).")
        return 1
    print(f"tuning on {device_name(device)} | commit {commit}")

    x5000 = gain_images(DATASET)
    data = {"train": lowlight.get_lowlight(DATASET, "train", math.inf, 0)}
    val = {p: lowlight.get_lowlight(DATASET, "val", p, 0) for p in SCORE_PHOTONS}

    rows = []
    print("step 1: DoG sigma_c (global + DoG)")
    for sc in SIGMA_C_GRID:
        gains = compute_gains(DATASET, sc, None, None, x5000)
        fe = build_frontend("P6", DATASET, retina_cfg(sc, None, None, gains["g"], None), norm_override="global")
        rows.append(run_point("dog", sc, None, None, gains, fe, data, val, a.epochs, device, commit))
    best_dog = select_dog(rows)
    best_dog["selected"] = 1
    sc = best_dog["sigma_c"]
    print(f"  -> sigma_c = {sc}")

    print("step 2: adaptation sigma_a x eps_rel (local + DoG)")
    rows2 = []
    for sa in SIGMA_A_GRID:
        for eps in EPS_GRID:
            gains = compute_gains(DATASET, sc, sa, eps, x5000)
            fe = build_frontend("P6", DATASET, retina_cfg(sc, sa, eps, gains["g"], gains["c_adapt"]))
            rows2.append(run_point("adapt", sc, sa, eps, gains, fe, data, val, a.epochs, device, commit))
    best_ad = select_adapt(rows2)
    best_ad["selected"] = 1
    sa, eps = best_ad["sigma_a"], best_ad["eps_rel"]
    print(f"  -> sigma_a = {sa}, eps_rel = {eps}")
    rows += rows2

    print("final gains")
    gains = {}
    for ds in DATASETS:
        gains[ds] = compute_gains(ds, sc, sa, eps)
        print(f"  {ds}: g = {gains[ds]['g']:.6f}  c_adapt = {gains[ds]['c_adapt']:.6f}")
    if a.no_write:
        return 0

    write_csv(RESULTS_DIR / "tuning_retina.csv", rows, COLUMNS)
    gtxt = "\n".join(f"  {ds + ':':9s} {{g: {gains[ds]['g']:.6f}, c_adapt: {gains[ds]['c_adapt']:.6f}}}"
                     for ds in DATASETS)
    (CONFIG_DIR / "retina.yaml").write_text(RETINA_TEMPLATE.format(
        date=time.strftime("%Y-%m-%d"), epochs=a.epochs, device=device_name(device), commit=commit,
        score_dog=best_dog["score"], score_adapt=best_ad["score"],
        sigma_c=sc, sigma_a=sa, eps_rel=eps, gains=gtxt))
    print("wrote", RESULTS_DIR / "tuning_retina.csv")
    print("wrote", CONFIG_DIR / "retina.yaml (FROZEN)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

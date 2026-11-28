"""Evaluation CLI: python -m src.evaluate --run runs/fmnist_P4_s0 (plan §3.4, §3.5).

For one trained run, evaluates the test set at every (photons, sigma_read) pair
(8 levels x sigma_read {0, 1}, clean only at 0 = 15 pairs) for the pipeline's native
normalization, plus ``norm_eval = fixed`` for P1 and P5. Writes

* ``eval.csv``  one row per (photons, sigma_read, norm_eval), exact §3.5 column order;
* ``preds.npz`` per-image predicted class (int8 [N_test]) under keys like ``pinf_r0_global``.

Rate encoding uses a CPU ``torch.Generator`` with seed 7, reset at the start of every
(light level, sigma_read, normalization) pass, so the spikes are identical on every machine.
Batch size 500 (base.yaml ``evaluation.batch_size``).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch

from . import lowlight
from .encoding import encode, eval_generator
from .models import build_model, count_macs, input_shape, predict_snn, synops
from .pipelines import build_frontend, eval_norm_modes, frontend_macs, get_pipeline
from .utils import env_versions, git_hash, load_yaml, save_yaml, write_csv

EVAL_COLUMNS = [
    "run_id", "dataset", "pipeline", "model", "encoding", "seed", "T", "photons", "sigma_read", "norm_eval",
    "accuracy", "n_images",
    "input_spikes_per_img", "spikes_L1", "spikes_L2", "spikes_L3", "spikes_out", "spikes_per_img",
    "synops_per_img", "macs_per_img", "frontend_macs_per_img",
    "energy_body_pJ", "energy_frontend_pJ", "energy_total_pJ",
]

TRAIN_LOG_COLUMNS = ["epoch", "train_loss", "train_acc", "val_acc", "epoch_time_s"]


# --------------------------------------------------------------------------- helpers
def resolve_device(name: str | None = None) -> torch.device:
    """``cuda`` if available, else ``cpu`` (``mps`` only when asked for explicitly)."""
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


def photons_label(photons: float) -> str:
    return "inf" if math.isinf(float(photons)) else str(int(photons))


def preds_key(photons: float, sigma_read: float, norm_eval: str) -> str:
    """``p{photons}_r{sigma_read}_{norm_eval}``, e.g. ``pinf_r0_global``, ``p3_r1_local``."""
    return f"p{photons_label(photons)}_r{int(sigma_read)}_{norm_eval}"


def model_forward(model: torch.nn.Module, model_type: str, x: torch.Tensor, encoding: str, T: int,
                  generator: torch.Generator | None = None):
    """Front-end output ``x`` -> model output (SNN: (spk_out, mem_out); CNN: logits)."""
    if model_type == "snn":
        return model(encode(x, encoding, T, generator))
    return model(x)


def predict(model_type: str, out) -> torch.Tensor:
    if model_type == "snn":
        return predict_snn(*out)
    return out.argmax(dim=1)


# --------------------------------------------------------------------------- core loop
@torch.no_grad()
def evaluate_counts(model: torch.nn.Module, pipeline_id: str, frontend: Callable, counts: torch.Tensor,
                    labels: torch.Tensor, photons: float, T: int, device: torch.device,
                    batch_size: int = 500, generator: torch.Generator | None = None) -> dict:
    """Run one pass over ``counts`` (CPU tensor [N,1,H,W]) and return predictions and spike stats.

    Returns ``{"preds": int64 ndarray [N], "correct": int, "n": int,
    "spike_sums": {layer: float}, "synops_sum": float}`` (sums over images; SNN only)."""
    spec = get_pipeline(pipeline_id)
    model_type, enc = spec["model"], spec["encoding"]
    model.eval()
    n = int(counts.shape[0])
    preds = np.empty(n, dtype=np.int64)
    correct = 0
    spike_sums: dict[str, float] = {}
    synops_sum = 0.0
    for start in range(0, n, batch_size):
        c = counts[start:start + batch_size].to(device)
        y = labels[start:start + batch_size].to(device)
        x = frontend(c, photons)
        out = model_forward(model, model_type, x, enc, T, generator)
        p = predict(model_type, out)
        preds[start:start + len(p)] = p.cpu().numpy()
        correct += int((p == y).sum().item())
        if model_type == "snn":
            for k, v in model.spike_counts.items():
                spike_sums[k] = spike_sums.get(k, 0.0) + float(v.to(torch.float64).sum().item())
            synops_sum += float(synops(model, model.spike_counts).sum().item())
    return {"preds": preds, "correct": correct, "n": n, "spike_sums": spike_sums, "synops_sum": synops_sum}


def make_row(cfg: Mapping, res: Mapping, photons: float, sigma_read: float, norm_eval: str,
             macs: int, fe_macs: int) -> dict:
    """One eval.csv row (plan §3.5). CNN rows leave spike / SynOps columns empty; SNN rows have macs 0."""
    run, spec = cfg["run"], get_pipeline(cfg["run"]["pipeline"])
    energy = cfg["energy"]
    n = res["n"]
    row = {
        "run_id": run["run_id"], "dataset": run["dataset"], "pipeline": run["pipeline"],
        "model": spec["model"], "encoding": spec["encoding"], "seed": run["seed"],
        "T": cfg["encoding"]["T"] if spec["model"] == "snn" else None,
        "photons": photons_label(photons), "sigma_read": int(sigma_read), "norm_eval": norm_eval,
        "accuracy": res["correct"] / n if n else float("nan"), "n_images": n,
        "frontend_macs_per_img": int(fe_macs),
        "energy_frontend_pJ": fe_macs * float(energy["e_mac_pJ"]),
    }
    if spec["model"] == "snn":
        per = {k: v / n for k, v in res["spike_sums"].items()}
        layers = [k for k in per if k.startswith("L")]
        row.update({
            "input_spikes_per_img": per["input"],
            "spikes_L1": per.get("L1"), "spikes_L2": per.get("L2"), "spikes_L3": per.get("L3"),
            "spikes_out": per["out"],
            "spikes_per_img": sum(per[k] for k in layers) + per["out"],
            "synops_per_img": res["synops_sum"] / n,
            "macs_per_img": 0,
        })
        row["energy_body_pJ"] = row["synops_per_img"] * float(energy["e_ac_pJ"])
    else:
        row["macs_per_img"] = int(macs)
        row["energy_body_pJ"] = macs * float(energy["e_mac_pJ"])
    row["energy_total_pJ"] = row["energy_body_pJ"] + row["energy_frontend_pJ"]
    return row


# --------------------------------------------------------------------------- run-level API
def load_run(run_dir: str | Path, device: torch.device | str = "cpu") -> tuple[dict, torch.nn.Module]:
    """Load ``config.yaml`` and the best-validation ``model.pt`` (always via map_location='cpu')."""
    run_dir = Path(run_dir)
    cfg = load_yaml(run_dir / "config.yaml")
    spec = get_pipeline(cfg["run"]["pipeline"])
    model = build_model(spec["model"], cfg["run"]["dataset"], spec["in_channels"], cfg.get("snn"))
    state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return cfg, model.to(device).eval()


def evaluate_run(run_dir: str | Path, device: torch.device | None = None, limit: int | None = None,
                 data_fn: Callable | None = None, log: Callable = print) -> list[dict]:
    """Evaluate a finished run and write eval.csv + preds.npz into ``run_dir``.

    ``data_fn(photons, sigma_read) -> (counts, labels)`` replaces ``lowlight.get_lowlight`` (tests).
    ``limit`` evaluates only the first N test images (smoke tests only)."""
    run_dir = Path(run_dir)
    device = device or resolve_device()
    cfg, model = load_run(run_dir, device)
    if cfg["run"].get("status") != "complete":
        log(f"WARNING: {run_dir.name}: training status is {cfg['run'].get('status')!r}, not 'complete'")
    run = cfg["run"]
    pid, ds = run["pipeline"], run["dataset"]
    spec = get_pipeline(pid)
    T = int(cfg["encoding"]["T"])
    bs = int(cfg["evaluation"]["batch_size"])
    seed7 = int(cfg["evaluation"]["rate_generator_seed"])
    macs = count_macs(model, input_shape(ds, spec["in_channels"])) if spec["model"] == "cnn" else 0
    fe_macs = frontend_macs(pid, ds, cfg.get("retina"))
    modes = eval_norm_modes(pid)
    frontends = {m: build_frontend(pid, ds, cfg.get("retina"), norm_override=m) for m in modes}
    get = data_fn or (lambda p, r: lowlight.get_lowlight(ds, "test", p, r))

    rows: dict[str, list[dict]] = {m: [] for m in modes}
    preds: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    for p, r in lowlight.all_levels():
        counts, labels = get(p, r)
        if limit:
            counts, labels = counts[:limit], labels[:limit]
        for m in modes:
            g = eval_generator(seed7)  # reset for every (level, sigma_read, norm) pass
            res = evaluate_counts(model, pid, frontends[m], counts, labels, p, T, device, bs, g)
            row = make_row(cfg, res, p, r, m, macs, fe_macs)
            rows[m].append(row)
            preds[preds_key(p, r, m)] = res["preds"].astype(np.int8)
            spk = f"  spikes/img {row['spikes_per_img']:.0f}" if spec["model"] == "snn" else ""
            log(f"  {m:6s} photons {photons_label(p):>4s} r{r}  acc {row['accuracy']:.4f}{spk}")
    all_rows = [row for m in modes for row in rows[m]]
    write_csv(run_dir / "eval.csv", all_rows, EVAL_COLUMNS)
    np.savez_compressed(run_dir / "preds.npz", **preds)
    secs = time.perf_counter() - t0

    cfg["evaluation_run"] = {
        "git_commit": git_hash(), "device": str(device), "device_name": device_name(device),
        "n_rows": len(all_rows), "limit": limit, "seconds": round(secs, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "env": env_versions(),
    }
    save_yaml(cfg, run_dir / "config.yaml")
    log(f"{run['run_id']}: wrote {len(all_rows)} rows to eval.csv and {len(preds)} arrays to preds.npz "
        f"({secs:.0f} s on {device_name(device)})")
    return all_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run directory, e.g. runs/mnist_P1_s0")
    ap.add_argument("--device", default=None, help="cuda / cpu / mps (default: cuda if available)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test only: first N test images")
    args = ap.parse_args(argv)
    evaluate_run(args.run, resolve_device(args.device), args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())

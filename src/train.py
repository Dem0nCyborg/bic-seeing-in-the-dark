"""Training CLI: python -m src.train --dataset fmnist --pipeline P4 --seed 0 [--resume] (plan §3.4).

Protocol A: train on clean images (counts = 1000 * I at photons = inf, through the pipeline's
front end). Adam, batch 128, early stopping on clean validation accuracy (patience 5), keeping
the best-validation checkpoint (plan §2.2).

Run directory ``runs/{run_id}/`` (plan §3.5):
* ``config.yaml``    fully resolved config + git commit, retina params, environment, device;
                     ``run.status`` is ``running`` during training and ``complete`` at the end
* ``model.pt``       best-validation ``state_dict`` (CPU tensors, loads with map_location="cpu")
* ``last.pt``        resume checkpoint, written every epoch, deleted when training completes
* ``train_log.csv``  ``epoch, train_loss, train_acc, val_acc, epoch_time_s``

SNN loss: ``snntorch.functional.ce_rate_loss`` (locked). The pre-approved fallback
(cross-entropy on output membrane summed over time) is selected with ``snn.loss: membrane_ce``
in base.yaml and, if used, applies to every SNN.

Training spikes use the device's global RNG (seeded by the training seed). Validation uses the
same fixed CPU generator (seed 7) as test evaluation, so validation accuracy is deterministic.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from . import lowlight
from .encoding import eval_generator
from .evaluate import (TRAIN_LOG_COLUMNS, device_name, evaluate_counts, model_forward, predict,
                       resolve_device)
from .models import build_model
from .pipelines import build_frontend, get_pipeline
from .utils import (RUNS_DIR, env_versions, git_hash, load_config, load_yaml, make_run_id, save_yaml,
                    set_seed, write_csv)

SNN_LOSSES = ("ce_rate_loss", "membrane_ce")


def loss_fn(model_type: str, out, y: torch.Tensor, snn_loss: str = "ce_rate_loss") -> torch.Tensor:
    if model_type == "cnn":
        return F.cross_entropy(out, y)
    spk_out, mem_out = out
    if snn_loss == "ce_rate_loss":
        import snntorch.functional as SF

        return SF.ce_rate_loss()(spk_out, y)
    if snn_loss == "membrane_ce":
        return F.cross_entropy(mem_out.sum(dim=0), y)
    raise ValueError(f"unknown SNN loss {snn_loss!r}; allowed: {SNN_LOSSES}")


def clean_split(dataset: str, split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean counts (1000 * I) and labels for a split (Protocol A)."""
    return lowlight.get_lowlight(dataset, split, math.inf, 0)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: Mapping) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def resolved_config(dataset: str, pipeline: str, seed: int, device: torch.device,
                    overrides: Mapping | None = None, debug: Mapping | None = None) -> dict:
    cfg = load_config(dataset, pipeline, overrides)
    cfg["run"] = {
        "run_id": make_run_id(dataset, pipeline, seed),
        "dataset": dataset, "pipeline": pipeline, "seed": int(seed),
        "pipeline_spec": dict(get_pipeline(pipeline)),
        "git_commit": git_hash(), "device": str(device), "device_name": device_name(device),
        "status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "debug": dict(debug) if debug else None,
    }
    cfg["env"] = env_versions()
    if cfg["snn"]["loss"] not in SNN_LOSSES:
        raise ValueError(f"snn.loss must be one of {SNN_LOSSES}")
    return cfg


def train_run(dataset: str, pipeline: str, seed: int, *, resume: bool = False,
              device: torch.device | None = None, runs_dir: str | Path | None = None,
              max_epochs: int | None = None, limit_train: int | None = None,
              limit_val: int | None = None, overwrite: bool = False,
              data: Mapping | None = None, overrides: Mapping | None = None,
              log: Callable = print) -> dict:
    """Train one run; returns the final ``config`` dict. ``data`` = {"train": (counts, labels),
    "val": (counts, labels)} replaces the dataset download (tests)."""
    device = device or resolve_device()
    run_id = make_run_id(dataset, pipeline, seed)
    run_dir = Path(runs_dir) if runs_dir is not None else RUNS_DIR
    run_dir = run_dir / run_id
    last_path, best_path = run_dir / "last.pt", run_dir / "model.pt"
    cfg_path, log_path = run_dir / "config.yaml", run_dir / "train_log.csv"

    if cfg_path.exists() and not overwrite:
        prev = load_yaml(cfg_path)
        if prev.get("run", {}).get("status") == "complete":
            log(f"{run_id}: already complete (use --overwrite to retrain)")
            return prev
        if not resume:
            raise RuntimeError(f"{run_dir} exists with an unfinished run; use --resume or --overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)

    debug = {k: v for k, v in {"max_epochs": max_epochs, "limit_train": limit_train,
                                "limit_val": limit_val}.items() if v is not None}
    cfg = resolved_config(dataset, pipeline, seed, device, overrides, debug)
    spec = cfg["run"]["pipeline_spec"]
    model_type, T = spec["model"], int(cfg["encoding"]["T"])
    tr = cfg["training"]
    n_epochs = int(max_epochs if max_epochs is not None else tr["max_epochs"])
    patience = int(tr["early_stopping_patience"])
    bs = int(tr["batch_size"])
    snn_loss = cfg["snn"]["loss"]

    # data: clean counts on the device
    if data is None:
        data = {"train": clean_split(dataset, "train"), "val": clean_split(dataset, "val")}
    xtr, ytr = data["train"]
    xva, yva = data["val"]
    if limit_train:
        xtr, ytr = xtr[:limit_train], ytr[:limit_train]
    if limit_val:
        xva, yva = xva[:limit_val], yva[:limit_val]
    xtr, ytr = xtr.to(device), ytr.to(device)
    frontend = build_frontend(pipeline, dataset, cfg.get("retina"))

    set_seed(seed)
    model = build_model(model_type, dataset, spec["in_channels"], cfg["snn"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(tr["lr"]))
    shuffle_gen = torch.Generator().manual_seed(int(seed))

    start_epoch, best_val, best_epoch, bad_epochs, log_rows = 1, -1.0, 0, 0, []
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        shuffle_gen.set_state(ck["shuffle_gen"])
        _set_rng_state(ck["rng"])
        start_epoch = ck["epoch"] + 1
        best_val, best_epoch, bad_epochs = ck["best_val"], ck["best_epoch"], ck["bad_epochs"]
        log_rows = ck["log_rows"]
        cfg["run"]["started"] = ck.get("started", cfg["run"]["started"])
        cfg["run"]["resumed_at_epoch"] = start_epoch
        log(f"{run_id}: resuming at epoch {start_epoch} (best val {best_val:.4f} at epoch {best_epoch})")
    save_yaml(cfg, cfg_path)

    log(f"{run_id}: {model_type} {spec['encoding']} T={T if model_type == 'snn' else '-'} | "
        f"train {len(ytr)} val {len(yva)} | max {n_epochs} epochs | {device_name(device)}")
    stopped_early = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, n_epochs + 1):
        if bad_epochs >= patience:
            stopped_early = True
            break
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(ytr), generator=shuffle_gen).to(device)
        loss_sum, correct, n_seen = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            y = ytr[idx]
            x = frontend(xtr[idx], math.inf)
            out = model_forward(model, model_type, x, spec["encoding"], T)
            loss = loss_fn(model_type, out, y, snn_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                loss_sum += float(loss.item()) * len(y)
                correct += int((predict(model_type, out) == y).sum().item())
                n_seen += len(y)
        res = evaluate_counts(model, pipeline, frontend, xva, yva, math.inf, T, device,
                              int(cfg["evaluation"]["batch_size"]),
                              eval_generator(int(cfg["evaluation"]["rate_generator_seed"])))
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        val_acc = res["correct"] / res["n"]
        log_rows.append({"epoch": epoch, "train_loss": round(loss_sum / n_seen, 6),
                         "train_acc": round(correct / n_seen, 6), "val_acc": round(val_acc, 6),
                         "epoch_time_s": round(dt, 2)})
        if val_acc > best_val:
            best_val, best_epoch, bad_epochs = val_acc, epoch, 0
            _atomic_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_path)
        else:
            bad_epochs += 1
        write_csv(log_path, log_rows, TRAIN_LOG_COLUMNS)
        _atomic_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                      "shuffle_gen": shuffle_gen.get_state(), "rng": _rng_state(), "epoch": epoch,
                      "best_val": best_val, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                      "log_rows": log_rows, "started": cfg["run"]["started"]}, last_path)
        log(f"  epoch {epoch:2d}  loss {loss_sum / n_seen:.4f}  train {correct / n_seen:.4f}  "
            f"val {val_acc:.4f}{' *' if bad_epochs == 0 else ''}  {dt:.1f} s")
    else:
        stopped_early = bad_epochs >= patience and epoch < n_epochs

    times = [r["epoch_time_s"] for r in log_rows]
    cfg["run"].update({
        "status": "complete", "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epochs_trained": len(log_rows), "best_epoch": best_epoch, "best_val_acc": round(best_val, 6),
        "stopped_early": bool(stopped_early),
        "mean_epoch_time_s": round(float(np.mean(times)), 2) if times else None,
        "total_train_time_s": round(float(np.sum(times)), 1) if times else None,
    })
    save_yaml(cfg, cfg_path)
    if last_path.exists():
        last_path.unlink()
    log(f"{run_id}: done. best val {best_val:.4f} at epoch {best_epoch}; "
        f"mean epoch {cfg['run']['mean_epoch_time_s']} s")
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=["mnist", "fmnist", "cifar10g"])
    ap.add_argument("--pipeline", required=True, choices=[f"P{i}" for i in range(1, 9)])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--resume", action="store_true", help="continue from runs/{run_id}/last.pt")
    ap.add_argument("--overwrite", action="store_true", help="retrain even if the run is complete")
    ap.add_argument("--device", default=None, help="cuda / cpu / mps (default: cuda if available)")
    ap.add_argument("--runs-dir", default=None, help="parent of the run directory (default: runs/)")
    g = ap.add_argument_group("smoke tests only (recorded in config.yaml under run.debug)")
    g.add_argument("--max-epochs", type=int, default=None)
    g.add_argument("--limit-train", type=int, default=None)
    g.add_argument("--limit-val", type=int, default=None)
    a = ap.parse_args(argv)
    train_run(a.dataset, a.pipeline, a.seed, resume=a.resume, device=resolve_device(a.device),
              runs_dir=a.runs_dir, max_epochs=a.max_epochs, limit_train=a.limit_train,
              limit_val=a.limit_val, overwrite=a.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Single-image API for the live demo (plan §3.4, Phase 8).

A thin layer over the existing modules; it holds no model, front-end or encoding logic of its own:

* ``load_pipeline`` loads a trained run with ``evaluate.load_run`` (``map_location="cpu"``) and builds
  its front end with ``pipelines.build_frontend``.
* ``run_pipeline`` simulates the light level (``lowlight.simulate``), runs the front end, encodes
  (``encoding.encode``), runs the model, predicts (``models.predict_snn`` / argmax) and explains the
  prediction with ``xai.gradcam_with_output``. Energy uses the constants of ``configs/base.yaml``.

Randomness, so that every result can be reproduced:

* Photon noise: ``noise_seed=None`` uses the deterministic test-set generator of the light level
  (``lowlight.noise_rng(dataset, "test", photons, sigma_read)``) on this one image;
  ``noise_seed=k`` uses ``default_rng([2026, dataset_id, 1, level_index, sigma_read, k])``.
  Passing ``counts`` skips the simulation (the demo passes the exact noisy test images that the
  evaluation used, stored in ``demo/assets/samples.npz``).
* Rate spikes: a CPU ``torch.Generator`` seeded 7 (the evaluation seed) when ``noise_seed`` is None,
  else seeded ``noise_seed``.

Energy figures are estimates (Horowitz 2014, 45 nm per-operation costs), not measurements.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import lowlight
from .data import DATASET_IDS
from .encoding import EVAL_GENERATOR_SEED, encode, eval_generator
from .evaluate import load_run
from .models import count_macs, input_shape, predict_snn, synops
from .pipelines import IMAGE_SIZE, build_frontend, frontend_macs, get_pipeline
from .utils import RUNS_DIR, make_run_id
from .xai import gradcam_with_output

TEST_SPLIT_ID = lowlight.SPLIT_IDS["test"]


@dataclass
class Pipeline:
    """A trained pipeline ready for single-image inference on CPU."""

    dataset: str
    pipeline_id: str
    seed: int
    run_id: str
    model_type: str
    encoding: str
    in_channels: int
    T: int
    model: torch.nn.Module
    frontend: Callable[[torch.Tensor, float], torch.Tensor]
    macs: int                      # CNN body MACs per image (0 for SNN)
    frontend_macs: int             # front-end MACs per image
    e_ac_pJ: float
    e_mac_pJ: float
    clean_accuracy: float | None = None
    cfg: dict = field(default_factory=dict, repr=False)
    device: torch.device = torch.device("cpu")


def load_pipeline(dataset: str, pipeline_id: str, seed: int = 0, device: str = "cpu",
                  runs_dir: str | Path | None = None) -> Pipeline:
    """Load ``runs/{dataset}_{pipeline_id}_s{seed}`` (best-validation weights) for inference."""
    run_id = make_run_id(dataset, pipeline_id, seed)
    run_dir = Path(runs_dir or RUNS_DIR) / run_id
    if not (run_dir / "model.pt").exists():
        raise FileNotFoundError(f"no trained model at {run_dir}")
    dev = torch.device(device)
    cfg, model = load_run(run_dir, dev)
    spec = get_pipeline(pipeline_id)
    retina_cfg = cfg.get("retina")
    macs = count_macs(model, input_shape(dataset, spec["in_channels"])) if spec["model"] == "cnn" else 0
    return Pipeline(
        dataset=dataset, pipeline_id=pipeline_id, seed=int(seed), run_id=run_id,
        model_type=spec["model"], encoding=spec["encoding"], in_channels=int(spec["in_channels"]),
        T=int(cfg["encoding"]["T"]), model=model,
        frontend=build_frontend(pipeline_id, dataset, retina_cfg),
        macs=int(macs), frontend_macs=int(frontend_macs(pipeline_id, dataset, retina_cfg)),
        e_ac_pJ=float(cfg["energy"]["e_ac_pJ"]), e_mac_pJ=float(cfg["energy"]["e_mac_pJ"]),
        clean_accuracy=_clean_accuracy(run_dir, pipeline_id), cfg=cfg, device=dev,
    )


def _clean_accuracy(run_dir: Path, pipeline_id: str) -> float | None:
    """Clean test accuracy of the run (native normalization) from its eval.csv, if present."""
    path = run_dir / "eval.csv"
    if not path.exists():
        return None
    import csv
    native = get_pipeline(pipeline_id)["norm"]
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["photons"] == "inf" and row["norm_eval"] == native and row["sigma_read"] == "0":
                return float(row["accuracy"])
    return None


# --------------------------------------------------------------------------- noise
def noise_generator(dataset: str, photons: float, sigma_read: float = 0,
                    noise_seed: int | None = None) -> np.random.Generator:
    """Photon-noise generator: the test-set generator of the level, or a resampled one."""
    if noise_seed is None:
        return lowlight.noise_rng(dataset, "test", photons, sigma_read)
    seed = [lowlight.NOISE_SEED_BASE, DATASET_IDS[dataset], TEST_SPLIT_ID,
            lowlight.level_index(photons), int(sigma_read), int(noise_seed)]
    return np.random.default_rng(seed)


def simulate_image(image: torch.Tensor | np.ndarray, dataset: str, photons: float, sigma_read: float = 0,
                   noise_seed: int | None = None) -> torch.Tensor:
    """Photon counts ``[1,H,W]`` for one clean image ``[1,H,W]`` in [0, 1] (``lowlight.simulate``)."""
    img = _as_image(image, dataset)
    return lowlight.simulate(img, photons, sigma_read, noise_generator(dataset, photons, sigma_read, noise_seed))


def _as_image(image, dataset: str) -> torch.Tensor:
    img = torch.as_tensor(np.asarray(image, dtype=np.float32))
    if img.dim() == 2:
        img = img.unsqueeze(0)
    size = IMAGE_SIZE[dataset]
    if tuple(img.shape) != (1, size, size):
        raise ValueError(f"{dataset} image must be [1,{size},{size}] in [0, 1], got {tuple(img.shape)}")
    return img.clamp(0.0, 1.0)


# --------------------------------------------------------------------------- forward
def _spike_generator(noise_seed: int | None) -> torch.Generator:
    return eval_generator(EVAL_GENERATOR_SEED if noise_seed is None else int(noise_seed))


def _probs(pipe: Pipeline, out) -> torch.Tensor:
    """SNN: softmax over output spike counts; CNN: softmax over logits. ``[B, 10]``."""
    logits = out[0].sum(dim=0) if pipe.model_type == "snn" else out
    return torch.softmax(logits.to(torch.float64), dim=1).to(torch.float32)


def _predict(pipe: Pipeline, out) -> torch.Tensor:
    return predict_snn(*out) if pipe.model_type == "snn" else out.argmax(dim=1)


@torch.no_grad()
def run_batch(pipe: Pipeline, counts: torch.Tensor, photons: float,
              generator: torch.Generator | None = None) -> dict:
    """Predictions for a batch of counts ``[B,1,H,W]`` (no Grad-CAM).

    Same steps as ``evaluate.evaluate_counts``: with the evaluation generator (seed 7, reset per
    pass) and the evaluation batch, the predictions equal ``preds.npz``."""
    x = pipe.frontend(counts.to(pipe.device), photons)
    if pipe.model_type == "snn":
        out = pipe.model(encode(x, pipe.encoding, pipe.T, generator))
    else:
        out = pipe.model(x)
    return {"frontend": x.cpu(), "pred": _predict(pipe, out).cpu(), "probs": _probs(pipe, out).cpu()}


def run_pipeline(pipe: Pipeline, image, photons: float, sigma_read: float = 0,
                 noise_seed: int | None = None, *, counts: torch.Tensor | None = None,
                 target_class: int | None = None, with_cam: bool = True) -> dict:
    """Run one clean image ``[1,H,W]`` in [0, 1] through the pipeline at a light level (plan §3.4).

    Returns ``noisy_input [H,W]`` (counts / exposure, clipped to [0, 1]), ``counts [1,H,W]``,
    ``frontend [C,H,W]``, ``pred``, ``probs [10]``, ``spikes_per_img`` (all LIF layers incl. output,
    excl. input; None for CNN), ``input_spikes``, ``synops`` (None for CNN), ``energy_pJ`` (estimate,
    body + front end) with ``energy_body_pJ`` / ``energy_frontend_pJ``, ``out_raster [T,10]`` (SNN
    only, else None), ``cam [H,W]`` >= 0 (Grad-CAM of ``target_class``, default the predicted class;
    None when ``with_cam`` is False) and ``cam_target``."""
    if counts is None:
        counts = simulate_image(image, pipe.dataset, photons, sigma_read, noise_seed)
    counts = torch.as_tensor(counts, dtype=torch.float32)
    if counts.dim() == 2:
        counts = counts.unsqueeze(0)
    c = counts.unsqueeze(0).to(pipe.device)                     # [1,1,H,W]
    x = pipe.frontend(c, photons)                               # [1,C,H,W]
    model = pipe.model
    model.eval()
    res: dict = {"counts": counts.cpu(), "frontend": x[0].cpu()}
    exposure = float(lowlight.LAMBDA_REF) if math.isinf(float(photons)) else float(photons)
    res["noisy_input"] = torch.clamp(counts[0] / exposure, 0.0, 1.0).cpu()

    x_in = encode(x, pipe.encoding, pipe.T, _spike_generator(noise_seed)) if pipe.model_type == "snn" else x
    with torch.no_grad():
        out = model(x_in)
        spike_counts = dict(model.spike_counts) if pipe.model_type == "snn" else None
    pred = int(_predict(pipe, out)[0])
    res["pred"] = pred
    res["probs"] = _probs(pipe, out)[0].cpu()

    fe_pJ = pipe.frontend_macs * pipe.e_mac_pJ
    if pipe.model_type == "snn":
        layers = [k for k in spike_counts if k != "input"]
        res["spikes_per_img"] = float(sum(float(spike_counts[k][0]) for k in layers))
        res["input_spikes"] = float(spike_counts["input"][0])
        res["synops"] = float(synops(model, spike_counts)[0])
        body = res["synops"] * pipe.e_ac_pJ
        res["out_raster"] = out[0][:, 0, :].cpu()               # [T, 10]
    else:
        res["spikes_per_img"] = res["input_spikes"] = res["synops"] = None
        body = pipe.macs * pipe.e_mac_pJ
        res["out_raster"] = None
    res["energy_body_pJ"] = float(body)
    res["energy_frontend_pJ"] = float(fe_pJ)
    res["energy_pJ"] = float(body + fe_pJ)

    target = pred if target_class is None else int(target_class)
    res["cam_target"] = target
    res["cam"] = None
    if with_cam:
        cam, _ = gradcam_with_output(model, pipe.model_type, x_in, target)
        res["cam"] = cam[0].cpu()
    return res

"""Pipeline registry and front-end builder (plan §3.3, §3.4).

A front end turns low-light photon counts into the network input ``x`` in [0, 1]:
noise -> normalization or adaptation -> DoG -> ON/OFF split -> fixed gain (plan §2.2).
Encoding (rate / latency / none) is applied afterwards by ``src.encoding.encode``.

* fixed / global normalization: ``lowlight.normalize`` (no parameters, 0 front-end MACs)
* local adaptation: ``retina.local_adapt`` with sigma_a, eps_rel and the dataset's c_adapt
* DoG ON/OFF: ``retina.dog_onoff`` with sigma_c and the dataset's gain g (2 output channels)

Retina values come from ``configs/retina.yaml`` (passed in as ``retina_cfg``); for cifar10g every
sigma is scaled by 32/28 (``retina.dataset_params``).
"""
from __future__ import annotations

from typing import Callable, Mapping

import torch

from . import lowlight, retina

# plan §3.3 (exact)
PIPELINES: dict[str, dict] = {
    "P1": {"norm": "global", "dog": False, "encoding": "rate", "model": "snn", "in_channels": 1, "tier": "core"},
    "P2": {"norm": "global", "dog": False, "encoding": "latency", "model": "snn", "in_channels": 1, "tier": "core"},
    "P3": {"norm": "global", "dog": True, "encoding": "rate", "model": "snn", "in_channels": 2, "tier": "core"},
    "P4": {"norm": "local", "dog": True, "encoding": "rate", "model": "snn", "in_channels": 2, "tier": "core"},
    "P5": {"norm": "global", "dog": False, "encoding": "none", "model": "cnn", "in_channels": 1, "tier": "core"},
    "P6": {"norm": "local", "dog": True, "encoding": "none", "model": "cnn", "in_channels": 2, "tier": "core"},
    "P7": {"norm": "local", "dog": False, "encoding": "rate", "model": "snn", "in_channels": 1, "tier": "core"},
    "P8": {"norm": "local", "dog": True, "encoding": "latency", "model": "snn", "in_channels": 2, "tier": "stretch S2"},
}

IMAGE_SIZE = {"mnist": 28, "fmnist": 28, "cifar10g": 32}

# Evaluation-only fixed-exposure variants (plan §3.3)
EVAL_FIXED = ("P1", "P5")

Frontend = Callable[[torch.Tensor, float], torch.Tensor]


def get_pipeline(pipeline_id: str) -> dict:
    if pipeline_id not in PIPELINES:
        raise ValueError(f"unknown pipeline {pipeline_id!r}; allowed: {tuple(PIPELINES)}")
    return PIPELINES[pipeline_id]


def eval_norm_modes(pipeline_id: str) -> list[str]:
    """Norm modes a trained pipeline is evaluated with: native first, then ``fixed`` for P1/P5."""
    native = get_pipeline(pipeline_id)["norm"]
    return [native] + (["fixed"] if pipeline_id in EVAL_FIXED else [])


def _needs_retina(spec: Mapping, norm: str) -> bool:
    return norm == "local" or bool(spec["dog"])


def build_frontend(pipeline_id: str, dataset: str, retina_cfg: Mapping | None,
                   norm_override: str | None = None) -> Frontend:
    """Callable ``f(counts [B,1,H,W], photons) -> x [B, in_channels, H, W]`` in [0, 1].

    ``norm_override`` replaces the pipeline's normalization (used for ``norm_eval = fixed``).
    Runs on whatever device ``counts`` is on. Local adaptation does not use ``photons``."""
    spec = get_pipeline(pipeline_id)
    norm = norm_override or spec["norm"]
    if norm not in ("fixed", "global", "local"):
        raise ValueError(f"unknown norm mode {norm!r}")
    dog = bool(spec["dog"])
    rp = retina.dataset_params(dataset, retina_cfg) if _needs_retina(spec, norm) else {}
    if norm == "local":
        retina.require(rp, ("sigma_a", "eps_rel", "c_adapt"), f"{pipeline_id} local adaptation")
    if dog:
        retina.require(rp, ("sigma_c", "g"), f"{pipeline_id} DoG ON/OFF")

    def frontend(counts: torch.Tensor, photons: float) -> torch.Tensor:
        if norm == "local":
            x = retina.local_adapt(counts, rp["sigma_a"], rp["eps_rel"], rp["c_adapt"])
        else:
            x = lowlight.normalize(counts, photons, norm)
        if dog:
            x = retina.dog_onoff(x, rp["sigma_c"], rp["g"])
        return x

    frontend.pipeline_id = pipeline_id  # type: ignore[attr-defined]
    frontend.norm = norm                # type: ignore[attr-defined]
    frontend.dog = dog                  # type: ignore[attr-defined]
    return frontend


def frontend_macs_per_pixel(norm: str, dog: bool, dataset: str, retina_cfg: Mapping | None) -> int:
    """Plan §2.2: DoG = K_s^2 (one combined kernel); local adaptation = K_a^2 + 2; fixed/global = 0."""
    macs = 0
    if norm == "local" or dog:
        rp = retina.dataset_params(dataset, retina_cfg)
    if norm == "local":
        retina.require(rp, ("sigma_a",), "local adaptation MACs")
        macs += retina.kernel_size(rp["sigma_a"]) ** 2 + 2
    if dog:
        retina.require(rp, ("sigma_c",), "DoG MACs")
        macs += retina.kernel_size(retina.SIGMA_S_RATIO * rp["sigma_c"]) ** 2
    return macs


def frontend_macs(pipeline_id: str, dataset: str, retina_cfg: Mapping | None) -> int:
    """Front-end MACs per image (plan §2.2), counted as direct 2-D convolution. Global / fixed = 0."""
    spec = get_pipeline(pipeline_id)
    size = IMAGE_SIZE[dataset]
    return size * size * frontend_macs_per_pixel(spec["norm"], bool(spec["dog"]), dataset, retina_cfg)

"""Pipeline registry and front-end builder (plan §3.3, §3.4).

A front end turns low-light photon counts into the network input ``x`` in [0, 1]:
noise -> normalization or adaptation -> DoG -> ON/OFF split -> fixed gain (plan §2.2).
Encoding (rate / latency / none) is applied afterwards by ``src.encoding.encode``.

Phase 2 implements the non-retina front ends (P1, P2, P5 with global or fixed normalization).
Anything that needs local adaptation or DoG (P3, P4, P6, P7, P8) raises NotImplementedError
until Phase 3 adds ``src.retina``.
"""
from __future__ import annotations

from typing import Callable, Mapping

import torch

from . import lowlight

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
    Runs on whatever device ``counts`` is on."""
    spec = get_pipeline(pipeline_id)
    norm = norm_override or spec["norm"]
    if norm not in ("fixed", "global", "local"):
        raise ValueError(f"unknown norm mode {norm!r}")
    if _needs_retina(spec, norm):
        raise NotImplementedError(
            f"{pipeline_id} (norm={norm}, dog={spec['dog']}) needs the retina front end (Phase 3)")

    def frontend(counts: torch.Tensor, photons: float) -> torch.Tensor:
        return lowlight.normalize(counts, photons, norm)

    frontend.pipeline_id = pipeline_id  # type: ignore[attr-defined]
    frontend.norm = norm                # type: ignore[attr-defined]
    return frontend


def frontend_macs(pipeline_id: str, dataset: str, retina_cfg: Mapping | None) -> int:
    """Front-end MACs per image (plan §2.2). Global / fixed normalization costs 0."""
    spec = get_pipeline(pipeline_id)
    if _needs_retina(spec, spec["norm"]):
        raise NotImplementedError(f"{pipeline_id} front-end MACs need the retina front end (Phase 3)")
    return 0

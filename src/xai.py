"""Grad-CAM for SNN and CNN (single-image API), attribution precision and deletion curves.

Plan references: §2.2 (metrics), §3.4 (``gradcam`` signature), Phase 6.

Grad-CAM, the same procedure for both model types:

* Layer: output of the last conv block, after pooling and the activation (LIF spikes for the
  SNN, ReLU for the CNN). It is taken as the input of ``model.fc`` through a forward pre-hook, so
  the models in ``src.models`` are used unchanged.
* Target score: the **true class**. SNN: output membrane potential of that class summed over time;
  CNN: its logit.
* SNN: activations ``A_t`` and their gradients (through the surrogate spike gradient of the output
  LIF layer). ``alpha_c`` = mean of the gradients over space and time;
  ``CAM = ReLU(sum_c alpha_c * sum_t A_{t,c})``. CNN: the same without the time axis.
* Bilinear upsampling (``align_corners=False``) from the last block's grid to the input size.

``gradcam`` works on one image (the demo calls it); ``gradcam_batch`` does the same for a batch.
Images in a batch never interact (no BatchNorm), so both give the same maps.

Attribution precision (MNIST, F-MNIST): share of the CAM mass (the CAM is >= 0, so all of it is
positive) inside the object mask ``clean image > 0.1``; reported next to the mask area fraction
(the chance level) as ``lift = precision / mask fraction``.

Deletion: the top 0, 10, ..., 50% most attributed pixels have their photon counts set to 0, then the
front end and the model are run again. Pixels are ranked by CAM value, highest first; ties
(e.g. an all-zero CAM) are broken by pixel index (stable sort), so the order is deterministic.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MASK_THRESHOLD = 0.1
DELETION_FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
XAI_SEED = 123
XAI_PER_DATASET = 16
N_CLASSES = 10


# --------------------------------------------------------------------------- Grad-CAM
def _targets(target_class, batch: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(target_class, dtype=torch.long, device=device).reshape(-1)
    if t.numel() == 1 and batch > 1:
        t = t.expand(batch)
    if t.numel() != batch:
        raise ValueError(f"target_class has {t.numel()} entries for a batch of {batch}")
    return t


def activations_and_gradients(model: nn.Module, model_type: str, x_input: torch.Tensor, target_class
                              ) -> tuple[torch.Tensor, torch.Tensor, object]:
    """Last-block activations ``A`` and gradients ``dScore/dA`` of the target class, plus the output.

    ``x_input``: SNN encoded spikes ``[T,B,C,H,W]``; CNN front-end output ``[B,C,H,W]``.
    Returns ``A`` and ``G`` shaped SNN ``[T,B,C,h,w]`` / CNN ``[B,C,h,w]`` and the detached model
    output (SNN ``(spk_out, mem_out)``, CNN logits). Parameter gradients are never touched."""
    if model_type not in ("snn", "cnn"):
        raise ValueError(f"unknown model type {model_type!r}")
    want = 5 if model_type == "snn" else 4
    if x_input.dim() != want:
        raise ValueError(f"{model_type} input must have {want} dims, got {tuple(x_input.shape)}")
    B = x_input.shape[1] if model_type == "snn" else x_input.shape[0]
    store: dict[str, torch.Tensor] = {}

    def capture(_mod, args):
        a = args[0].detach().requires_grad_(True)   # leaf: gradient w.r.t. the activations only
        store["a"] = a
        return (a,)

    with torch.enable_grad():
        handle = model.fc.register_forward_pre_hook(capture)
        try:
            out = model(x_input)
        finally:
            handle.remove()
        score = out[1].sum(dim=0) if model_type == "snn" else out      # [B, 10]
        tgt = _targets(target_class, B, score.device)
        sel = score.gather(1, tgt.view(-1, 1)).sum()
        (grad,) = torch.autograd.grad(sel, store["a"])

    a = store["a"].detach()
    C = model.convs[-1].out_channels
    side = int(round((a.shape[-1] // C) ** 0.5))
    shape = (a.shape[0], B, C, side, side) if model_type == "snn" else (B, C, side, side)
    out = (out[0].detach(), out[1].detach()) if model_type == "snn" else out.detach()
    return a.reshape(shape), grad.reshape(shape), out


def gradcam_with_output(model: nn.Module, model_type: str, x_input: torch.Tensor, target_class
                        ) -> tuple[torch.Tensor, object]:
    """Batched Grad-CAM. Returns ``(cam [B,H,W] >= 0, model output)``.

    ``x_input``: SNN encoded spikes ``[T,B,C,H,W]``; CNN front-end output ``[B,C,H,W]``.
    ``target_class``: int or ``[B]`` class indices. The model output (SNN: ``(spk_out, mem_out)``,
    CNN: logits) is returned detached, so predictions come from the same forward pass."""
    A, G, out = activations_and_gradients(model, model_type, x_input, target_class)
    if model_type == "snn":
        alpha = G.mean(dim=(0, 3, 4))                                  # space and time
        A = A.sum(dim=0)                                               # sum_t A_t
    else:
        alpha = G.mean(dim=(2, 3))
    cam = F.relu((alpha[:, :, None, None] * A).sum(dim=1))            # [B, h, w]
    H, W = x_input.shape[-2:]
    cam = F.interpolate(cam.unsqueeze(1), size=(int(H), int(W)), mode="bilinear", align_corners=False)
    return cam[:, 0].clamp_min(0.0), out


def gradcam_batch(model: nn.Module, model_type: str, x_input: torch.Tensor, target_class) -> torch.Tensor:
    """Grad-CAM for a batch: ``[B, H, W]`` >= 0 (input layout as in ``gradcam_with_output``)."""
    return gradcam_with_output(model, model_type, x_input, target_class)[0]


def gradcam(model: nn.Module, model_type: str, x_input: torch.Tensor, target_class: int) -> torch.Tensor:
    """Grad-CAM of one image (plan §3.4): ``[H, W]`` >= 0.

    ``x_input``: SNN ``[T,C,H,W]`` (or ``[T,1,C,H,W]``) encoded spikes; CNN ``[C,H,W]`` (or
    ``[1,C,H,W]``) front-end output. ``target_class``: the class to explain (the true class in the
    experiments)."""
    if model_type == "snn":
        if x_input.dim() == 4:
            x_input = x_input.unsqueeze(1)
        if x_input.dim() != 5 or x_input.shape[1] != 1:
            raise ValueError(f"single-image SNN input must be [T,C,H,W], got {tuple(x_input.shape)}")
    elif model_type == "cnn":
        if x_input.dim() == 3:
            x_input = x_input.unsqueeze(0)
        if x_input.dim() != 4 or x_input.shape[0] != 1:
            raise ValueError(f"single-image CNN input must be [C,H,W], got {tuple(x_input.shape)}")
    else:
        raise ValueError(f"unknown model type {model_type!r}")
    return gradcam_batch(model, model_type, x_input, int(target_class))[0]


# --------------------------------------------------------------------------- precision
def object_mask(images: torch.Tensor, threshold: float = MASK_THRESHOLD) -> torch.Tensor:
    """Object mask ``clean image > threshold``: images ``[B,1,H,W]`` (or ``[B,H,W]``) -> bool ``[B,H,W]``."""
    if images.dim() == 4:
        images = images[:, 0]
    return images > threshold


def attribution_precision(cam: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Share of the CAM mass inside the mask, per image: ``[B]`` (NaN where the CAM is all zero)."""
    cam = cam.to(torch.float64).clamp_min(0.0)
    total = cam.sum(dim=(-2, -1))
    inside = (cam * mask.to(cam.dtype)).sum(dim=(-2, -1))
    return torch.where(total > 0, inside / total.clamp_min(1e-300), torch.full_like(total, float("nan")))


def mask_fraction(mask: torch.Tensor) -> torch.Tensor:
    """Area fraction of the mask per image ``[B]`` (the chance level of the precision)."""
    return mask.to(torch.float64).mean(dim=(-2, -1))


def precision_summary(prec: torch.Tensor, mfrac: torch.Tensor) -> dict:
    """Mean precision and mask fraction over images with a non-zero CAM, and ``lift`` = their ratio."""
    valid = ~torch.isnan(prec)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"n_valid": 0, "precision": float("nan"), "mask_fraction": float("nan"), "lift": float("nan")}
    p = float(prec[valid].mean())
    m = float(mfrac[valid].mean())
    return {"n_valid": n_valid, "precision": p, "mask_fraction": m, "lift": p / m if m > 0 else float("nan")}


# --------------------------------------------------------------------------- deletion
def deletion_order(cam: torch.Tensor) -> torch.Tensor:
    """Pixel indices ``[B, H*W]`` from most to least attributed (stable: ties by pixel index)."""
    flat = cam.reshape(cam.shape[0], -1)
    return torch.argsort(-flat, dim=1, stable=True)


def delete_top(counts: torch.Tensor, cam: torch.Tensor, fraction: float) -> torch.Tensor:
    """Copy of ``counts`` ``[B,1,H,W]`` with the top ``fraction`` of pixels (by CAM) set to 0."""
    B, _, H, W = counts.shape
    k = int(round(float(fraction) * H * W))
    out = counts.clone()
    if k == 0:
        return out
    idx = deletion_order(cam)[:, :k]
    flat = out.view(B, H * W)
    flat.scatter_(1, idx.to(flat.device), 0.0)
    return out


def area_under_deletion(fractions: Sequence[float], accuracy: Sequence[float]) -> float:
    """Trapezoid area under accuracy vs deleted fraction, divided by the fraction range
    (= mean accuracy over the curve). Lower means the deleted pixels mattered more."""
    f = np.asarray(fractions, dtype=np.float64)
    a = np.asarray(accuracy, dtype=np.float64)
    if len(f) < 2:
        raise ValueError("need at least two points")
    return float(np.sum((f[1:] - f[:-1]) * (a[1:] + a[:-1]) / 2.0) / (f[-1] - f[0]))


# --------------------------------------------------------------------------- XAI image selection
def select_xai_indices(labels: np.ndarray, n: int = XAI_PER_DATASET, seed: int = XAI_SEED) -> list[int]:
    """``n`` test indices stratified by class (plan Phase 6), sorted ascending.

    Every class gets ``n // 10`` images; the first ``n % 10`` classes of a seeded permutation get one
    more. Within a class the images are drawn without replacement with the same generator."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    order = rng.permutation(N_CLASSES)
    base, extra = divmod(int(n), N_CLASSES)
    picked: list[int] = []
    for rank, c in enumerate(order):
        quota = base + (1 if rank < extra else 0)
        pool = np.flatnonzero(labels == c)
        picked.extend(int(i) for i in rng.choice(pool, size=quota, replace=False))
    return sorted(picked)

"""Tests for the single-image demo API (src/inference.py, plan §3.4, Phase 8)."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
import torch

from src import lowlight
from src.encoding import eval_generator
from src.evaluate import preds_key
from src.inference import load_pipeline, run_batch, run_pipeline, simulate_image
from src.pipelines import IMAGE_SIZE
from src.utils import RUNS_DIR

KEYS = {"noisy_input", "frontend", "pred", "probs", "spikes_per_img", "synops", "energy_pJ",
        "out_raster", "cam"}
DEMO = [(ds, pid) for ds in ("mnist", "fmnist", "cifar10g") for pid in ("P1", "P4", "P5", "P6")]


def _image(ds: str, seed: int = 0) -> torch.Tensor:
    s = IMAGE_SIZE[ds]
    g = torch.Generator().manual_seed(seed)
    img = torch.zeros(1, s, s)
    img[:, s // 4: 3 * s // 4, s // 3: 2 * s // 3] = 0.8
    return (img + 0.1 * torch.rand(1, s, s, generator=g)).clamp(0, 1)


@pytest.fixture(scope="module")
def pipes():
    return {(ds, pid): load_pipeline(ds, pid) for ds, pid in DEMO}


@pytest.mark.parametrize("ds,pid", DEMO)
@pytest.mark.parametrize("photons", [math.inf, 3])
def test_run_pipeline_keys_and_shapes(pipes, ds, pid, photons):
    pipe = pipes[(ds, pid)]
    s = IMAGE_SIZE[ds]
    r = run_pipeline(pipe, _image(ds), photons)
    assert KEYS <= set(r)
    assert tuple(r["noisy_input"].shape) == (s, s)
    assert tuple(r["frontend"].shape) == (pipe.in_channels, s, s)
    assert float(r["frontend"].min()) >= 0 and float(r["frontend"].max()) <= 1
    assert 0 <= r["pred"] < 10
    assert tuple(r["probs"].shape) == (10,) and abs(float(r["probs"].sum()) - 1) < 1e-5
    assert tuple(r["cam"].shape) == (s, s) and float(r["cam"].min()) >= 0
    assert r["cam_target"] == r["pred"]
    if pipe.model_type == "snn":
        assert tuple(r["out_raster"].shape) == (pipe.T, 10)
        assert r["spikes_per_img"] >= 0 and r["synops"] >= 0
        expect = r["synops"] * pipe.e_ac_pJ + pipe.frontend_macs * pipe.e_mac_pJ
    else:
        assert r["out_raster"] is None and r["spikes_per_img"] is None and r["synops"] is None
        expect = pipe.macs * pipe.e_mac_pJ + pipe.frontend_macs * pipe.e_mac_pJ
    assert r["energy_pJ"] == pytest.approx(expect)


def test_models_load_on_cpu(pipes):
    for pipe in pipes.values():
        assert next(pipe.model.parameters()).device.type == "cpu"
        assert pipe.clean_accuracy is not None and 0.3 < pipe.clean_accuracy <= 1


def test_deterministic_and_resampling(pipes):
    pipe = pipes[("mnist", "P1")]
    img = _image("mnist")
    a = run_pipeline(pipe, img, 3)
    b = run_pipeline(pipe, img, 3)
    assert torch.equal(a["counts"], b["counts"]) and torch.equal(a["out_raster"], b["out_raster"])
    c = run_pipeline(pipe, img, 3, noise_seed=1)
    assert not torch.equal(a["counts"], c["counts"])
    clean = run_pipeline(pipe, img, math.inf)
    assert torch.allclose(clean["counts"], lowlight.clean_counts(img))


def test_counts_override_and_target_class(pipes):
    pipe = pipes[("mnist", "P5")]
    img = _image("mnist")
    counts = simulate_image(img, "mnist", 10, 0, noise_seed=5)
    r = run_pipeline(pipe, img, 10, counts=counts, target_class=3)
    assert torch.equal(r["counts"], counts) and r["cam_target"] == 3


def test_noise_default_uses_test_generator():
    img = _image("fmnist")
    k = simulate_image(img, "fmnist", 30, 1)
    ref = lowlight.simulate(img, 30, 1, lowlight.noise_rng("fmnist", "test", 30, 1))
    assert torch.equal(k, ref)


def test_rejects_wrong_image_size(pipes):
    with pytest.raises(ValueError):
        run_pipeline(pipes[("mnist", "P1")], torch.zeros(1, 32, 32), 3)


@pytest.mark.parametrize("ds,limit_s", [("mnist", 1.0), ("fmnist", 1.0), ("cifar10g", 3.0)])
def test_speed_per_pipeline(pipes, ds, limit_s):
    """Plan Phase 8: < 1 s per pipeline (MNIST/F-MNIST), < 3 s (CIFAR), Grad-CAM included."""
    img = _image(ds)
    for pid in ("P1", "P4", "P5", "P6"):
        pipe = pipes[(ds, pid)]
        run_pipeline(pipe, img, 3)                       # warm-up
        t0 = time.perf_counter()
        run_pipeline(pipe, img, 3)
        assert time.perf_counter() - t0 < limit_s


def test_single_image_path_equals_batch_path(pipes):
    """run_pipeline and run_batch run the same logic: same counts and spike seed -> same output."""
    for pid in ("P1", "P4", "P5"):
        pipe = pipes[("mnist", pid)]
        for i in range(8):
            counts = simulate_image(_image("mnist", i), "mnist", 3, 0)
            single = run_pipeline(pipe, None, 3, counts=counts, with_cam=False)
            batch = run_batch(pipe, counts.unsqueeze(0), 3, eval_generator(7))
            assert single["pred"] == int(batch["pred"][0])
            assert torch.allclose(single["probs"], batch["probs"][0])


# --------------------------------------------------------------------------- consistency (data)
@pytest.mark.data
@pytest.mark.parametrize("pid", ["P1", "P4", "P5"])
def test_consistency_with_evaluation(pipes, pid):
    """Plan Phase 8: accuracy through inference.py on 500 MNIST test images per light level is
    within 1.0 point of the evaluation (eval.csv / preds.npz, seed-0 run) on the same images.

    The evaluation's per-image predictions (preds.npz) are what eval.csv's accuracy is computed
    from; comparing on the same 500 images removes the image-sampling difference (up to ~8 points
    at 1 photon with read noise) that a 500-vs-10,000 comparison would add."""
    pipe = pipes[("mnist", pid)]
    preds = np.load(RUNS_DIR / f"mnist_{pid}_s0" / "preds.npz")
    for photons, sigma_read in lowlight.all_levels():
        counts, labels = lowlight.get_lowlight("mnist", "test", photons, sigma_read)
        c, y = counts[:500], labels[:500].numpy()
        ours = run_batch(pipe, c, photons, eval_generator(7))["pred"].numpy()
        ref = preds[preds_key(photons, sigma_read, pipe.frontend.norm)][:500].astype(np.int64)
        gap = abs((ours == y).mean() - (ref == y).mean())
        assert gap <= 0.010, (pid, photons, sigma_read, gap)
        assert (ours == ref).mean() >= 0.98, (pid, photons, sigma_read)

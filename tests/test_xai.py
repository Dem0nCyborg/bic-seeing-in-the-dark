"""Phase 6 tests: Grad-CAM (SNN and CNN, single image), attribution precision, deletion helpers,
XAI image selection. CPU only, synthetic inputs, no dataset downloads."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml

from src import xai
from src.encoding import encode
from src.models import build_model

REPO = Path(__file__).resolve().parents[1]
T = 25


def _model(model_type: str, dataset: str, in_ch: int, seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    return build_model(model_type, dataset, in_ch).eval()


def _input(model_type: str, dataset: str, in_ch: int, batch: int = 3, seed: int = 1) -> torch.Tensor:
    hw = 32 if dataset == "cifar10g" else 28
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(batch, in_ch, hw, hw, generator=g)
    if model_type == "snn":
        return encode(x, "rate", T, torch.Generator().manual_seed(seed))
    return x


def _strong_snn(dataset: str, in_ch: int) -> torch.nn.Module:
    """A random SNN with scaled-up weights so every layer spikes (random init is nearly silent)."""
    m = _model("snn", dataset, in_ch)
    with torch.no_grad():
        for conv in m.convs:
            conv.weight.mul_(4.0)
            conv.bias.fill_(0.2)
        m.fc.weight.mul_(4.0)
    return m


CASES = [("snn", "mnist", 1), ("snn", "mnist", 2), ("cnn", "mnist", 1), ("cnn", "fmnist", 2),
         ("snn", "cifar10g", 1), ("snn", "cifar10g", 2), ("cnn", "cifar10g", 1), ("cnn", "cifar10g", 2)]


# --------------------------------------------------------------------------- Grad-CAM
@pytest.mark.parametrize("model_type,dataset,in_ch", CASES)
def test_cam_has_input_shape_and_is_nonnegative(model_type, dataset, in_ch):
    m = _strong_snn(dataset, in_ch) if model_type == "snn" else _model(model_type, dataset, in_ch)
    x = _input(model_type, dataset, in_ch, batch=1)
    single = x[:, 0] if model_type == "snn" else x[0]            # [T,C,H,W] / [C,H,W]
    hw = 32 if dataset == "cifar10g" else 28
    for target in range(10):
        cam = xai.gradcam(m, model_type, single, target)
        assert cam.shape == (hw, hw)
        assert torch.isfinite(cam).all()
        assert (cam >= 0).all()


@pytest.mark.parametrize("dataset,in_ch", [("mnist", 1), ("mnist", 2), ("cifar10g", 1), ("cifar10g", 2)])
def test_snn_gradients_are_nonzero(dataset, in_ch):
    """The surrogate path works: the true-class membrane has non-zero gradients w.r.t. the spikes."""
    m = _strong_snn(dataset, in_ch)
    x = _input("snn", dataset, in_ch, batch=2)
    A, G, (spk_out, mem_out) = xai.activations_and_gradients(m, "snn", x, torch.tensor([3, 7]))
    assert A.shape[:2] == (T, 2) and G.shape == A.shape
    assert A.sum() > 0                                           # last block does spike
    assert torch.isfinite(G).all()
    assert G.abs().sum(dim=(0, 2, 3, 4)).min() > 0                # every image has gradient
    assert mem_out.shape == (T, 2, 10)


def test_gradcam_leaves_parameter_gradients_untouched_and_works_without_param_grads():
    m = _strong_snn("mnist", 1)
    x = _input("snn", "mnist", 1, batch=1)[:, 0]
    cam1 = xai.gradcam(m, "snn", x, 4)
    assert all(p.grad is None for p in m.parameters())
    for p in m.parameters():
        p.requires_grad_(False)
    cam2 = xai.gradcam(m, "snn", x, 4)
    assert torch.equal(cam1, cam2)


@pytest.mark.parametrize("model_type,dataset,in_ch", [("snn", "mnist", 2), ("cnn", "mnist", 1),
                                                      ("snn", "cifar10g", 1), ("cnn", "cifar10g", 2)])
def test_single_image_equals_batch(model_type, dataset, in_ch):
    m = _strong_snn(dataset, in_ch) if model_type == "snn" else _model(model_type, dataset, in_ch)
    x = _input(model_type, dataset, in_ch, batch=3)
    targets = torch.tensor([1, 5, 9])
    batch = xai.gradcam_batch(m, model_type, x, targets)
    for i in range(3):
        single = x[:, i] if model_type == "snn" else x[i]
        assert torch.allclose(xai.gradcam(m, model_type, single, int(targets[i])), batch[i], atol=1e-5)


def test_cnn_gradcam_matches_hand_computation():
    """For the CNN the logit is linear in the last block, so dLogit/dA = fc weights of the target."""
    m = _model("cnn", "mnist", 1)
    x = _input("cnn", "mnist", 1, batch=4)
    targets = torch.tensor([0, 3, 6, 9])
    with torch.no_grad():
        h = x
        for conv in m.convs:
            h = m.act(m.pool(conv(h)))
        alpha = m.fc.weight[targets].view(4, 32, 4, 4).mean(dim=(2, 3))
        ref = F.relu((alpha[:, :, None, None] * h).sum(1))
        ref = F.interpolate(ref[:, None], size=(28, 28), mode="bilinear", align_corners=False)[:, 0]
    assert torch.allclose(xai.gradcam_batch(m, "cnn", x, targets), ref, atol=1e-6)


def test_snn_gradcam_matches_definition():
    """alpha_c = mean gradient over space and time; CAM = ReLU(sum_c alpha_c sum_t A_tc), upsampled."""
    m = _strong_snn("mnist", 1)
    x = _input("snn", "mnist", 1, batch=2)
    tg = torch.tensor([2, 8])
    A, G, _ = xai.activations_and_gradients(m, "snn", x, tg)
    alpha = G.mean(dim=(0, 3, 4))
    ref = F.relu(torch.einsum("bc,bchw->bhw", alpha, A.sum(0)))
    ref = F.interpolate(ref[:, None], size=(28, 28), mode="bilinear", align_corners=False)[:, 0]
    assert torch.allclose(xai.gradcam_batch(m, "snn", x, tg), ref, atol=1e-5)


def test_snn_target_score_is_true_class_membrane():
    """Gradient of the summed membrane of class c w.r.t. the last block = what autograd gives directly."""
    m = _strong_snn("mnist", 1)
    x = _input("snn", "mnist", 1, batch=1)
    A, G, _ = xai.activations_and_gradients(m, "snn", x, 6)
    a = A.reshape(T, 1, -1).clone().requires_grad_(True)
    spk, mem = m._run_lif(m.lif_out, m.fc(a))
    (g_ref,) = torch.autograd.grad(mem[:, 0, 6].sum(), a)
    assert torch.allclose(G.reshape(T, 1, -1), g_ref, atol=1e-6)


def test_gradcam_rejects_wrong_shapes():
    m = _model("cnn", "mnist", 1)
    with pytest.raises(ValueError):
        xai.gradcam(m, "cnn", torch.rand(2, 1, 28, 28), 0)
    with pytest.raises(ValueError):
        xai.gradcam(m, "rnn", torch.rand(1, 28, 28), 0)
    s = _model("snn", "mnist", 1)
    with pytest.raises(ValueError):
        xai.gradcam(s, "snn", torch.rand(T, 2, 1, 28, 28), 0)


# --------------------------------------------------------------------------- precision
def test_precision_of_cam_equal_to_mask_is_one():
    g = torch.Generator().manual_seed(0)
    images = torch.rand(5, 1, 28, 28, generator=g)
    mask = xai.object_mask(images)
    prec = xai.attribution_precision(mask.float(), mask)
    assert torch.allclose(prec, torch.ones(5, dtype=torch.float64))


def test_precision_values_and_zero_cam():
    mask = torch.zeros(3, 4, 4, dtype=torch.bool)
    mask[:, :2] = True                                            # half the image
    cam = torch.zeros(3, 4, 4)
    cam[0] = 1.0                                                  # uniform -> chance (0.5)
    cam[1, 3, 3] = 2.0                                            # all outside -> 0
    prec = xai.attribution_precision(cam, mask)                   # image 2: zero CAM -> NaN
    assert prec[0].item() == pytest.approx(0.5) and prec[1].item() == 0.0 and math.isnan(prec[2].item())
    summ = xai.precision_summary(prec, xai.mask_fraction(mask))
    assert summ["n_valid"] == 2
    assert summ["precision"] == pytest.approx(0.25)
    assert summ["mask_fraction"] == pytest.approx(0.5)
    assert summ["lift"] == pytest.approx(0.5)


def test_object_mask_threshold():
    img = torch.tensor([[[[0.05, 0.1, 0.11, 1.0]]]])
    assert xai.object_mask(img).tolist() == [[[False, False, True, True]]]


# --------------------------------------------------------------------------- deletion
def test_delete_top_removes_the_most_attributed_pixels():
    counts = torch.full((2, 1, 4, 4), 7.0)
    cam = torch.arange(32, dtype=torch.float32).view(2, 4, 4)
    out = xai.delete_top(counts, cam, 0.25)                       # 4 of 16 pixels
    assert torch.equal(counts, torch.full((2, 1, 4, 4), 7.0))     # input untouched
    for b in range(2):
        zero = (out[b, 0] == 0).flatten()
        assert zero.sum() == 4
        assert zero[-4:].all()                                    # the highest CAM values
    assert torch.equal(xai.delete_top(counts, cam, 0.0), counts)


def test_deletion_order_is_stable_for_ties():
    cam = torch.zeros(1, 3, 3)
    assert xai.deletion_order(cam)[0].tolist() == list(range(9))


def test_area_under_deletion():
    assert xai.area_under_deletion([0, 0.5], [0.8, 0.8]) == pytest.approx(0.8)
    assert xai.area_under_deletion(xai.DELETION_FRACTIONS, [1, 0.8, 0.6, 0.4, 0.2, 0.0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        xai.area_under_deletion([0], [1])


# --------------------------------------------------------------------------- XAI images
def test_select_xai_indices_stratified_and_deterministic():
    labels = np.repeat(np.arange(10), 50)
    idx = xai.select_xai_indices(labels)
    assert idx == xai.select_xai_indices(labels)
    assert len(idx) == 16 and len(set(idx)) == 16 and idx == sorted(idx)
    counts = np.bincount(labels[idx], minlength=10)
    assert sorted(counts.tolist()) == [1] * 4 + [2] * 6


def test_xai_images_config_is_filled():
    cfg = yaml.safe_load((REPO / "configs" / "xai_images.yaml").read_text())
    assert cfg["status"] == "FROZEN" and cfg["selection_seed"] == 123
    for ds in ("mnist", "fmnist", "cifar10g"):
        idx, lab = cfg["indices"][ds], cfg["labels"][ds]
        assert len(idx) == 16 and len(set(idx)) == 16 and all(0 <= i < 10000 for i in idx)
        assert sorted(np.bincount(lab, minlength=10).tolist()) == [1] * 4 + [2] * 6

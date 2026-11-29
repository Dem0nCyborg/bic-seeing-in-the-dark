"""Retina front-end tests (plan Phase 3): DoG, ON/OFF, local adaptation, SciPy reference."""
import math

import numpy as np
import pytest
import torch
from scipy import ndimage

from src import retina as R

SIGMAS = [0.7, 1.0, 1.4, 1.6, 4.0, 6.0, 6 * 32 / 28]


def _img(b=3, h=28, w=28, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, 1, h, w, generator=g)


# --------------------------------------------------------------------------- kernels
@pytest.mark.parametrize("sigma,size", [(0.7, 7), (1.0, 7), (1.4, 11), (2.0, 13), (2.8, 19), (4.0, 25),
                                        (6.0, 37), (6 * 32 / 28, 43)])
def test_kernel_size_rule(sigma, size):
    assert R.kernel_size(sigma) == size == 2 * math.ceil(3 * sigma) + 1
    assert R.gaussian_kernel(sigma).shape == (size, size)


@pytest.mark.parametrize("sigma", SIGMAS)
def test_gaussian_sums_to_one_and_is_symmetric(sigma):
    g = R.gaussian_kernel(sigma).double()
    assert abs(float(g.sum()) - 1.0) < 1e-6
    assert torch.allclose(g, g.T) and torch.allclose(g, g.flip(0))
    assert (g > 0).all()


@pytest.mark.parametrize("sigma_c", [0.7, 1.0, 1.4, 1.4 * 32 / 28])
def test_dog_kernel_sums_to_zero(sigma_c):
    d = R.dog_kernel(sigma_c)
    assert d.shape[-1] == R.kernel_size(2 * sigma_c)
    assert abs(float(d.double().sum())) < 1e-6
    k = d.shape[-1] // 2
    assert d[k, k] > 0  # ON centre


# --------------------------------------------------------------------------- DoG ON/OFF
@pytest.mark.parametrize("sigma_c", [0.7, 1.0, 1.4])
@pytest.mark.parametrize("level", [0.0, 0.3, 1.0])
def test_uniform_image_gives_no_response(sigma_c, level):
    x = torch.full((2, 1, 28, 28), level)
    out = R.dog_onoff(x, sigma_c, gain=5.0)
    assert out.shape == (2, 2, 28, 28)
    assert out.abs().max() < 1e-5  # reflect padding: no fake edges at the border


@pytest.mark.parametrize("sigma_c", [0.7, 1.0, 1.4])
def test_on_off_exclusive_and_in_range(sigma_c):
    out = R.dog_onoff(_img(), sigma_c, gain=4.0)
    on, off = out[:, 0], out[:, 1]
    assert not ((on > 0) & (off > 0)).any()
    assert out.min() >= 0 and out.max() <= 1
    assert (on > 0).any() and (off > 0).any()


def test_on_responds_to_bright_spot_off_to_dark_spot():
    x = torch.full((1, 1, 28, 28), 0.5)
    x[0, 0, 14, 14] = 1.0
    x[0, 0, 5, 5] = 0.0
    out = R.dog_onoff(x, 1.0, gain=10.0)
    assert out[0, 0, 14, 14] > 0 and out[0, 1, 14, 14] == 0
    assert out[0, 1, 5, 5] > 0 and out[0, 0, 5, 5] == 0


def test_gain_scales_before_clip():
    x = _img(1)
    a, b = R.dog_onoff(x, 1.0, 1.0), R.dog_onoff(x, 1.0, 2.0)
    m = b < 1
    assert torch.allclose(b[m], 2 * a[m], atol=1e-6)


# --------------------------------------------------------------------------- local adaptation
def _counts(lam, b=3, seed=1, h=28):
    g = torch.Generator().manual_seed(seed)
    return torch.poisson(_img(b, h, h, seed) * lam, generator=g)


@pytest.mark.parametrize("c", [0.1, 10.0])
@pytest.mark.parametrize("sigma_a,eps_rel", [(4, 0.01), (6, 0.03), (6, 0.1)])
def test_local_adapt_scale_invariant(c, sigma_a, eps_rel):
    k = _counts(100.0)
    a = R.local_adapt(k, sigma_a, eps_rel, c_adapt=3.0)
    b = R.local_adapt(c * k, sigma_a, eps_rel, c_adapt=3.0)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_local_adapt_range_and_shape():
    x = R.local_adapt(_counts(3.0), 6, 0.03, 3.0)
    assert x.shape == (3, 1, 28, 28)
    assert x.min() >= 0 and x.max() <= 1
    assert torch.isfinite(x).all()


def test_local_adapt_uniform_image():
    k = torch.full((1, 1, 28, 28), 50.0)
    a = R.adapt_raw(k, 6, 0.1)
    assert torch.allclose(a, torch.full_like(a, 1 / 1.1), atol=1e-5)


def test_local_adapt_all_zero_image_is_zero():
    x = R.local_adapt(torch.zeros(2, 1, 28, 28), 6, 0.03, 3.0)
    assert torch.equal(x, torch.zeros_like(x))


def test_local_adapt_per_image_mean():
    k = _counts(100.0, b=2)
    both = R.adapt_raw(k, 6, 0.03)
    assert torch.allclose(both[1:], R.adapt_raw(k[1:], 6, 0.03), atol=1e-6)


# --------------------------------------------------------------------------- SciPy reference
def _scipy_filter(x, kernel):
    # torch "reflect" padding == scipy "mirror"
    return ndimage.correlate(x.astype(np.float64), kernel.astype(np.float64), mode="mirror")


@pytest.mark.parametrize("sigma", [0.7, 1.4, 4.0, 6.0, 6 * 32 / 28])
@pytest.mark.parametrize("hw", [28, 32])
def test_gaussian_filter_matches_scipy(sigma, hw):
    x = _img(2, hw, hw).numpy()
    ours = R.filter2d(torch.from_numpy(x), R.gaussian_kernel(sigma)).numpy()
    for i in range(2):
        ref = _scipy_filter(x[i, 0], R._gaussian_np(sigma))
        assert np.abs(ours[i, 0] - ref).max() < 1e-4
    # SciPy's own Gaussian (truncate = 3 sigma, rounded radius) agrees when the radius is the same
    if int(3 * sigma + 0.5) == R.kernel_size(sigma) // 2:
        ref2 = ndimage.gaussian_filter(x[0, 0].astype(np.float64), sigma, mode="mirror", truncate=3.0)
        assert np.abs(ours[0, 0] - ref2).max() < 1e-4


@pytest.mark.parametrize("sigma_c", [0.7, 1.0, 1.4])
def test_dog_onoff_matches_scipy(sigma_c):
    x = _img(2).numpy()
    g = 4.0
    ours = R.dog_onoff(torch.from_numpy(x), sigma_c, g).numpy()
    for i in range(2):
        r = (_scipy_filter(x[i, 0], R._gaussian_np(sigma_c, R.kernel_size(2 * sigma_c)))
             - _scipy_filter(x[i, 0], R._gaussian_np(2 * sigma_c)))
        on, off = np.clip(g * np.maximum(r, 0), 0, 1), np.clip(g * np.maximum(-r, 0), 0, 1)
        assert np.abs(ours[i, 0] - on).max() < 1e-4
        assert np.abs(ours[i, 1] - off).max() < 1e-4


@pytest.mark.parametrize("sigma_a,eps_rel", [(4, 0.01), (6, 0.1)])
def test_local_adapt_matches_scipy(sigma_a, eps_rel):
    k = _counts(30.0, b=2).numpy()
    c = 3.0
    ours = R.local_adapt(torch.from_numpy(k), sigma_a, eps_rel, c).numpy()
    for i in range(2):
        ki = k[i, 0].astype(np.float64)
        a = ki / (eps_rel * ki.mean() + _scipy_filter(ki, R._gaussian_np(sigma_a)))
        ref = np.clip(a / c, 0, 1)
        assert np.abs(ours[i, 0] - ref).max() < 1e-4


# --------------------------------------------------------------------------- gains and params
def test_gain_definitions():
    x = _img(4)
    g = R.gain_g(x, 1.0)
    v = np.percentile(R.dog_response(x, 1.0).abs().numpy(), 99)
    assert g == pytest.approx(1 / v)
    on_off = R.dog_onoff(x, 1.0, g)
    assert float((on_off.amax(dim=1) >= 1).double().mean()) == pytest.approx(0.01, abs=0.002)
    k = _counts(1000.0, b=4)
    c = R.gain_c_adapt(k, 6, 0.03)
    assert float((R.local_adapt(k, 6, 0.03, c) >= 1).double().mean()) == pytest.approx(0.01, abs=0.002)


def test_dataset_params_cifar_scaling():
    cfg = {"sigma_c": 1.0, "sigma_s_ratio": 2.0, "sigma_a": 6, "eps_rel": 0.03,
           "cifar_sigma_scale": 32 / 28, "gains": {"cifar10g": {"g": 2.0, "c_adapt": 3.0}}}
    p = R.dataset_params("cifar10g", cfg)
    assert p["sigma_c"] == pytest.approx(32 / 28) and p["sigma_a"] == pytest.approx(6 * 32 / 28)
    assert p["eps_rel"] == 0.03 and p["g"] == 2.0 and p["c_adapt"] == 3.0
    q = R.dataset_params("mnist", cfg)
    assert q["sigma_c"] == 1.0 and q["g"] is None
    with pytest.raises(ValueError):
        R.require(q, ("g",), "test")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_matches_cpu():
    k = _counts(10.0)
    a = R.dog_onoff(R.local_adapt(k, 6, 0.03, 3.0), 1.0, 4.0)
    b = R.dog_onoff(R.local_adapt(k.cuda(), 6, 0.03, 3.0), 1.0, 4.0).cpu()
    assert torch.allclose(a, b, atol=1e-5)

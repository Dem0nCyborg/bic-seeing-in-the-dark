"""CPU tests for the low-light simulator on synthetic tensors (run on CI)."""
import math

import numpy as np
import pytest
import torch

from src.lowlight import (
    LAMBDA_REF, PHOTONS, all_levels, array_sha256, checksum_key, clean_counts,
    level_index, noise_rng, normalize, simulate,
)

NOISY = [p for p in PHOTONS if not math.isinf(p)]


def synthetic(n=64, h=28, w=28, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, h, w, generator=g)


def test_constants_match_plan():
    assert LAMBDA_REF == 1000
    assert PHOTONS == [math.inf, 1000, 300, 100, 30, 10, 3, 1]
    assert [level_index(p) for p in PHOTONS] == list(range(8))
    assert len(list(all_levels())) == 15  # clean once + 7 levels x 2 sigma_read


@pytest.mark.parametrize("photons", NOISY)
@pytest.mark.parametrize("intensity", [0.05, 0.37, 1.0])
def test_mean_counts_match_lambda_times_I(photons, intensity):
    images = torch.full((200, 1, 28, 28), intensity)
    k = simulate(images, photons, 0, np.random.default_rng(123)).double()
    lam = photons * intensity
    se = math.sqrt(lam / k.numel())  # Poisson variance = mean
    assert abs(k.mean().item() - lam) < 3 * se


@pytest.mark.parametrize("photons", NOISY)
def test_poisson_variance_equals_mean(photons):
    images = torch.full((200, 1, 28, 28), 0.5)
    k = simulate(images, photons, 0, np.random.default_rng(5)).double()
    lam = photons * 0.5
    assert k.var().item() == pytest.approx(lam, rel=0.05)


def test_read_noise_adds_variance():
    images = torch.full((200, 1, 28, 28), 0.5)
    k0 = simulate(images, 100, 0, np.random.default_rng(1)).double()
    k1 = simulate(images, 100, 1, np.random.default_rng(1)).double()
    assert k1.var().item() == pytest.approx(50 + 1, rel=0.05)
    assert k0.var().item() == pytest.approx(50, rel=0.05)


@pytest.mark.parametrize("photons", NOISY)
@pytest.mark.parametrize("sigma_read", [0, 1])
def test_same_seed_same_output(photons, sigma_read):
    x = synthetic()
    a = simulate(x, photons, sigma_read, np.random.default_rng([2026, 1, 1, 3, sigma_read]))
    b = simulate(x, photons, sigma_read, np.random.default_rng([2026, 1, 1, 3, sigma_read]))
    assert torch.equal(a, b)


def test_different_seed_different_output():
    x = synthetic()
    a = simulate(x, 10, 0, np.random.default_rng(1))
    b = simulate(x, 10, 0, np.random.default_rng(2))
    assert not torch.equal(a, b)


@pytest.mark.parametrize("photons", NOISY)
@pytest.mark.parametrize("sigma_read", [0, 1])
def test_counts_nonnegative_float32_same_shape(photons, sigma_read):
    x = synthetic()
    k = simulate(x, photons, sigma_read, np.random.default_rng(0))
    assert k.dtype == torch.float32
    assert k.shape == x.shape
    assert (k >= 0).all()


def test_poisson_counts_are_integers_without_read_noise():
    k = simulate(synthetic(), 30, 0, np.random.default_rng(0))
    assert torch.equal(k, k.round())


def test_clean_is_1000_times_I_and_never_noised():
    x = synthetic()
    expected = (1000 * x.double()).float()
    assert torch.equal(clean_counts(x), expected)
    assert torch.equal(simulate(x, math.inf, 0, np.random.default_rng(0)), expected)
    with pytest.raises(ValueError):
        simulate(x, math.inf, 1, np.random.default_rng(0))


def test_zero_intensity_gives_zero_counts():
    k = simulate(torch.zeros(4, 1, 8, 8), 1, 0, np.random.default_rng(0))
    assert (k == 0).all()


def test_invalid_level_rejected():
    with pytest.raises(ValueError):
        simulate(synthetic(), 50, 0, np.random.default_rng(0))


def test_accepts_numpy_input():
    x = synthetic()
    a = simulate(x, 10, 0, np.random.default_rng(3))
    b = simulate(x.numpy(), 10, 0, np.random.default_rng(3))
    assert torch.equal(a, b)


def test_fixed_equals_global_on_clean():
    k = clean_counts(synthetic())
    assert torch.equal(normalize(k, math.inf, "fixed"), normalize(k, math.inf, "global"))
    assert torch.allclose(normalize(k, math.inf, "global"), synthetic(), atol=1e-6)


@pytest.mark.parametrize("photons", NOISY)
@pytest.mark.parametrize("sigma_read", [0, 1])
@pytest.mark.parametrize("mode", ["fixed", "global"])
def test_normalized_output_in_unit_range(photons, sigma_read, mode):
    k = simulate(synthetic(), photons, sigma_read, np.random.default_rng(0))
    x = normalize(k, photons, mode)
    assert x.min() >= 0 and x.max() <= 1
    assert x.dtype == torch.float32


def test_global_restores_brightness_fixed_does_not():
    x = torch.full((100, 1, 28, 28), 0.5)
    k = simulate(x, 10, 0, np.random.default_rng(0))
    assert normalize(k, 10, "global").mean().item() == pytest.approx(0.5, abs=0.02)
    assert normalize(k, 10, "fixed").mean().item() == pytest.approx(0.005, abs=0.001)


def test_normalize_rejects_local_and_unknown():
    k = clean_counts(synthetic())
    with pytest.raises(ValueError):
        normalize(k, math.inf, "local")
    with pytest.raises(ValueError):
        normalize(k, math.inf, "auto")


def test_noise_rng_seed_layout():
    a = noise_rng("fmnist", "test", 3, 1).integers(0, 2**31, 5)
    b = np.random.default_rng([2026, 1, 1, PHOTONS.index(3), 1]).integers(0, 2**31, 5)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        noise_rng("fmnist", "train", 3, 0)


def test_checksum_helpers():
    x = synthetic()
    assert array_sha256(x) == array_sha256(x.clone())
    assert array_sha256(x) != array_sha256(x + 1e-3)
    assert checksum_key("mnist", "test", math.inf, 0) == "mnist/test/pinf/r0"
    assert checksum_key("cifar10g", "val", 3, 1) == "cifar10g/val/p3/r1"


def test_known_values_are_stable():
    """Golden values: if this fails, the noise stream changed (NumPy version?) and the
    checksums in tests/lowlight_checksums.json will not match either."""
    x = np.linspace(0, 1, 16, dtype=np.float32).reshape(1, 1, 4, 4)
    k = simulate(x, 30, 1, np.random.default_rng([2026, 0, 1, 4, 1]))
    assert array_sha256(k) == GOLDEN_SHA


# Generated 2026-11-20 with numpy 2.5.3 (Linux x86_64).
GOLDEN_SHA = "c6bf8b0f2c9a687149b7c3c7658920385d12be56c1d5929dc27c7dfaa486ea84"

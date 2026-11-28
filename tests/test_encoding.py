"""Encoder tests (plan Phase 2): shapes, rate mean, latency timing, determinism."""
import hashlib

import pytest
import torch

from src.encoding import encode, eval_generator, latency_encode, rate_encode

T = 25


@pytest.mark.parametrize("enc", ["rate", "latency"])
def test_spike_encoders_shape_and_binary(enc):
    x = torch.rand(4, 2, 28, 28)
    s = encode(x, enc, T, eval_generator())
    assert s.shape == (T, 4, 2, 28, 28)
    assert s.dtype == torch.float32
    assert set(torch.unique(s).tolist()) <= {0.0, 1.0}


def test_none_returns_x_unchanged():
    x = torch.rand(3, 1, 28, 28)
    assert encode(x, "none", T) is x


def test_unknown_encoding_raises():
    with pytest.raises(ValueError):
        encode(torch.rand(1, 1, 4, 4), "phase", T)


def test_rate_mean_matches_intensity():
    levels = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.9, 1.0])
    x = levels.view(1, 1, 1, -1).expand(200, 1, 10, -1).contiguous()
    s = rate_encode(x, T, eval_generator())
    rate = s.mean(dim=(0, 1, 2, 3))
    n = T * 200 * 10
    se = torch.sqrt(levels * (1 - levels) / n)
    assert torch.all((rate - levels).abs() <= 4 * se + 1e-9)
    assert rate[0] == 0 and rate[-1] == 1  # x = 0 never spikes, x = 1 always spikes


def test_rate_clips_input():
    x = torch.tensor([-0.5, 1.7]).view(1, 1, 1, 2)
    s = rate_encode(x, T, eval_generator())
    assert s[..., 0].sum() == 0 and s[..., 1].sum() == T


def test_rate_generator_reproducible_and_reset():
    x = torch.rand(8, 1, 28, 28)
    a = rate_encode(x, T, eval_generator(7))
    b = rate_encode(x, T, eval_generator(7))
    c = rate_encode(x, T, eval_generator(8))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_rate_spikes_are_device_independent_golden():
    """Spikes come from a CPU generator, so they are identical on every machine and device.
    If this golden hash fails on some machine, its CPU random stream differs (see Phase 2 handover)."""
    x = torch.linspace(0, 1, 2 * 1 * 6 * 6).view(2, 1, 6, 6)
    s = rate_encode(x, T, eval_generator(7))
    h = hashlib.sha256(s.to(torch.uint8).numpy().tobytes()).hexdigest()
    assert int(s.sum()) == 900
    assert h == "16b747ee85d8be7bf2115e758a91d467f558bf74ca2a6c8c2531caa4f0d83ac0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rate_spikes_same_on_cuda():
    x = torch.rand(4, 1, 28, 28)
    a = rate_encode(x, T, eval_generator(7))
    b = rate_encode(x.cuda(), T, eval_generator(7))
    assert b.is_cuda and torch.equal(a, b.cpu())


def test_latency_at_most_one_spike_per_pixel():
    x = torch.rand(16, 2, 28, 28)
    s = latency_encode(x, T)
    assert s.sum(dim=0).max() <= 1


def test_latency_timing_and_threshold():
    x = torch.tensor([1.0, 0.5, 0.0, 0.009, 0.01, 0.75]).view(1, 1, 1, -1)
    s = latency_encode(x, T)[:, 0, 0, 0, :]  # [T, 6]
    total = s.sum(dim=0)
    assert total.tolist() == [1, 1, 0, 0, 1, 1]       # below 0.01 never spikes
    t = s.argmax(dim=0)
    assert t[0] == 0                                   # brightest spikes first
    assert t[1] == round(0.5 * (T - 1))                # 12
    assert t[4] == round((1 - 0.01) * (T - 1))         # 24 (darkest that still spikes)
    assert t[5] == round(0.25 * (T - 1))               # 6


def test_latency_ignores_generator():
    x = torch.rand(2, 1, 8, 8)
    assert torch.equal(encode(x, "latency", T, eval_generator(1)), encode(x, "latency", T, None))

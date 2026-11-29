"""Pipeline registry and front-end tests (plan §3.3, Phase 2)."""
import math

import pytest
import torch

from src import lowlight, retina
from src.pipelines import (PIPELINES, build_frontend, eval_norm_modes, frontend_macs)
from src.utils import load_config

TABLE = {  # plan §3.3
    "P1": ("global", False, "rate", "snn", 1),
    "P2": ("global", False, "latency", "snn", 1),
    "P3": ("global", True, "rate", "snn", 2),
    "P4": ("local", True, "rate", "snn", 2),
    "P5": ("global", False, "none", "cnn", 1),
    "P6": ("local", True, "none", "cnn", 2),
    "P7": ("local", False, "rate", "snn", 1),
    "P8": ("local", True, "latency", "snn", 2),
}


def test_registry_matches_plan_table():
    assert set(PIPELINES) == set(TABLE)
    for pid, (norm, dog, enc, model, cin) in TABLE.items():
        s = PIPELINES[pid]
        assert (s["norm"], s["dog"], s["encoding"], s["model"], s["in_channels"]) == (norm, dog, enc, model, cin)


@pytest.mark.parametrize("pid", list(TABLE))
def test_registry_matches_config_files(pid):
    cfg = load_config("mnist", pid)["pipeline"]
    s = PIPELINES[pid]
    for k in ("norm", "dog", "encoding", "model", "in_channels"):
        assert cfg[k] == s[k], (pid, k)
    assert cfg["eval_fixed"] == (pid in ("P1", "P5"))


def test_eval_norm_modes():
    assert eval_norm_modes("P1") == ["global", "fixed"]
    assert eval_norm_modes("P5") == ["global", "fixed"]
    assert eval_norm_modes("P2") == ["global"]
    assert eval_norm_modes("P4") == ["local"]


@pytest.mark.parametrize("pid", ["P1", "P2", "P5"])
@pytest.mark.parametrize("photons", [math.inf, 1000, 30, 1])
def test_global_frontend_equals_normalize(pid, photons):
    rng = torch.Generator().manual_seed(0)
    counts = torch.poisson(torch.rand(4, 1, 28, 28, generator=rng) * (1000 if math.isinf(photons) else photons))
    f = build_frontend(pid, "mnist", None)
    x = f(counts, photons)
    assert x.shape == (4, 1, 28, 28)
    assert torch.equal(x, lowlight.normalize(counts, photons, "global"))
    assert x.min() >= 0 and x.max() <= 1


def test_fixed_override():
    counts = torch.full((1, 1, 2, 2), 30.0)
    xf = build_frontend("P1", "mnist", None, norm_override="fixed")(counts, 30)
    xg = build_frontend("P1", "mnist", None)(counts, 30)
    assert torch.allclose(xf, torch.full_like(counts, 0.03))
    assert torch.allclose(xg, torch.ones_like(counts))


def test_clean_frontend_recovers_image():
    img = torch.rand(2, 1, 28, 28)
    x = build_frontend("P1", "mnist", None)(lowlight.clean_counts(img), math.inf)
    assert torch.allclose(x, img, atol=1e-6)


RCFG = {"status": "TEST", "sigma_c": 1.0, "sigma_s_ratio": 2.0, "sigma_a": 6, "eps_rel": 0.03,
        "cifar_sigma_scale": 32 / 28,
        "gains": {ds: {"g": 4.0, "c_adapt": 3.0} for ds in ("mnist", "fmnist", "cifar10g")}}


@pytest.mark.parametrize("pid", ["P3", "P4", "P6", "P7", "P8"])
@pytest.mark.parametrize("dataset,hw", [("mnist", 28), ("cifar10g", 32)])
@pytest.mark.parametrize("photons", [math.inf, 100, 3])
def test_retina_frontends_shape_and_range(pid, dataset, hw, photons):
    lam = 1000 if math.isinf(photons) else photons
    counts = torch.poisson(torch.rand(3, 1, hw, hw, generator=torch.Generator().manual_seed(0)) * lam)
    x = build_frontend(pid, dataset, RCFG)(counts, photons)
    assert x.shape == (3, PIPELINES[pid]["in_channels"], hw, hw)
    assert x.min() >= 0 and x.max() <= 1 and torch.isfinite(x).all()


def test_retina_frontends_compose_retina_functions():
    counts = torch.poisson(torch.rand(2, 1, 28, 28, generator=torch.Generator().manual_seed(1)) * 30)
    xg = lowlight.normalize(counts, 30, "global")
    xa = retina.local_adapt(counts, 6, 0.03, 3.0)
    assert torch.equal(build_frontend("P3", "mnist", RCFG)(counts, 30), retina.dog_onoff(xg, 1.0, 4.0))
    assert torch.equal(build_frontend("P7", "mnist", RCFG)(counts, 30), xa)
    for pid in ("P4", "P6", "P8"):
        assert torch.equal(build_frontend(pid, "mnist", RCFG)(counts, 30), retina.dog_onoff(xa, 1.0, 4.0))


def test_cifar_frontend_uses_scaled_sigmas():
    counts = torch.poisson(torch.rand(1, 1, 32, 32, generator=torch.Generator().manual_seed(2)) * 100)
    s = 32 / 28
    ref = retina.dog_onoff(retina.local_adapt(counts, 6 * s, 0.03, 3.0), 1.0 * s, 4.0)
    assert torch.allclose(build_frontend("P4", "cifar10g", RCFG)(counts, 100), ref)


def test_local_frontend_ignores_photons():
    counts = torch.poisson(torch.rand(2, 1, 28, 28, generator=torch.Generator().manual_seed(3)) * 10)
    f = build_frontend("P4", "mnist", RCFG)
    assert torch.equal(f(counts, 10), f(counts, math.inf))


@pytest.mark.parametrize("pid", ["P3", "P4", "P6", "P7", "P8"])
def test_retina_frontend_needs_values(pid):
    untuned = {"status": "UNTUNED", "sigma_c": None, "sigma_a": None, "eps_rel": None,
               "gains": {"mnist": {"g": None, "c_adapt": None}}}
    with pytest.raises(ValueError):
        build_frontend(pid, "mnist", untuned)
    with pytest.raises(ValueError):
        build_frontend(pid, "mnist", None)


def test_local_override():
    counts = torch.poisson(torch.rand(1, 1, 28, 28, generator=torch.Generator().manual_seed(4)) * 10)
    x = build_frontend("P1", "mnist", RCFG, norm_override="local")(counts, 10)
    assert torch.equal(x, retina.local_adapt(counts, 6, 0.03, 3.0))


@pytest.mark.parametrize("pid,dataset,expected", [
    # 28x28: K_s(sigma_s = 2) = 13 -> 169; K_a(6) = 37 -> 1369 + 2
    ("P3", "mnist", 784 * 169),
    ("P4", "mnist", 784 * (169 + 1371)),
    ("P6", "fmnist", 784 * (169 + 1371)),
    ("P7", "mnist", 784 * 1371),
    ("P8", "mnist", 784 * (169 + 1371)),
    # 32x32: sigma_s = 2*32/28 = 2.286 -> K 15; sigma_a = 6.857 -> K 43
    ("P3", "cifar10g", 1024 * 225),
    ("P4", "cifar10g", 1024 * (225 + 43 * 43 + 2)),
])
def test_frontend_macs_retina(pid, dataset, expected):
    assert frontend_macs(pid, dataset, RCFG) == expected


@pytest.mark.parametrize("pid", ["P1", "P2", "P5"])
def test_frontend_macs_zero_for_global(pid):
    assert frontend_macs(pid, "mnist", None) == 0

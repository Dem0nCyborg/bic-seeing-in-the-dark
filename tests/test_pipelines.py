"""Pipeline registry and front-end tests (plan §3.3, Phase 2)."""
import math

import pytest
import torch

from src import lowlight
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


@pytest.mark.parametrize("pid", ["P3", "P4", "P6", "P7", "P8"])
def test_retina_pipelines_not_implemented_yet(pid):
    with pytest.raises(NotImplementedError):
        build_frontend(pid, "mnist", None)
    with pytest.raises(NotImplementedError):
        frontend_macs(pid, "mnist", None)


def test_local_override_not_implemented_yet():
    with pytest.raises(NotImplementedError):
        build_frontend("P1", "mnist", None, norm_override="local")


@pytest.mark.parametrize("pid", ["P1", "P2", "P5"])
def test_frontend_macs_zero_for_global(pid):
    assert frontend_macs(pid, "mnist", None) == 0

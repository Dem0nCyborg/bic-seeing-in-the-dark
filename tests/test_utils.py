"""CPU tests for src.utils (run on CI)."""
import csv
import random

import numpy as np
import pytest
import torch

from src.utils import (
    DATASETS, PIPELINES, deep_merge, load_config, make_run_dir, make_run_id,
    save_yaml, load_yaml, set_seed, write_csv,
)


def test_set_seed_reproducible():
    set_seed(3)
    a = (random.random(), np.random.rand(), torch.rand(3))
    set_seed(3)
    b = (random.random(), np.random.rand(), torch.rand(3))
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])
    assert torch.backends.cudnn.benchmark is False


def test_deep_merge():
    base = {"a": 1, "b": {"c": 2, "d": 3}}
    out = deep_merge(base, {"b": {"d": 4}, "e": 5})
    assert out == {"a": 1, "b": {"c": 2, "d": 4}, "e": 5}
    assert base["b"]["d"] == 3  # input untouched


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("pipeline", PIPELINES)
def test_load_config_every_combination(dataset, pipeline):
    cfg = load_config(dataset, pipeline)
    assert cfg["dataset"]["name"] == dataset
    assert cfg["pipeline"]["id"] == pipeline
    assert cfg["lowlight"]["lambda_ref"] == 1000
    assert cfg["encoding"]["T"] == 25
    assert cfg["retina"]["status"] in ("UNTUNED", "FROZEN")
    assert "max_epochs_compressed" not in cfg["training"]


def test_config_values_match_plan():
    assert load_config("mnist", "P1")["training"]["max_epochs"] == 10
    assert load_config("fmnist", "P1")["training"]["max_epochs"] == 30  # plan v1.2
    c = load_config("cifar10g", "P4")
    assert c["track"] in ("standard", "compressed")
    assert c["training"]["max_epochs"] == (30 if c["track"] == "compressed" else 40)
    assert c["training"]["lr"] == 5e-4
    assert load_config("cifar10g", "P4", {"track": "standard"})["training"]["max_epochs"] == 40
    assert load_config("mnist", "P1")["training"]["lr"] == 1e-3
    assert load_config("cifar10g", "P4", {"track": "compressed"})["training"]["max_epochs"] == 30
    p = {pid: load_config("mnist", pid)["pipeline"] for pid in PIPELINES}
    table = {  # plan §3.3: norm, dog, encoding, model, in_channels
        "P1": ("global", False, "rate", "snn", 1), "P2": ("global", False, "latency", "snn", 1),
        "P3": ("global", True, "rate", "snn", 2), "P4": ("local", True, "rate", "snn", 2),
        "P5": ("global", False, "none", "cnn", 1), "P6": ("local", True, "none", "cnn", 2),
        "P7": ("local", False, "rate", "snn", 1), "P8": ("local", True, "latency", "snn", 2),
    }
    for pid, row in table.items():
        q = p[pid]
        assert (q["norm"], q["dog"], q["encoding"], q["model"], q["in_channels"]) == row
    assert [pid for pid in PIPELINES if p[pid]["eval_fixed"]] == ["P1", "P5"]


def test_load_config_rejects_unknown():
    with pytest.raises(ValueError):
        load_config("cifar100", "P1")
    with pytest.raises(ValueError):
        load_config("mnist", "P9")


def test_run_ids():
    assert make_run_id("fmnist", "P4", 1) == "fmnist_P4_s1"
    assert make_run_id("fmnist", "P1", 0, T=10) == "fmnist_P1_T10_s0"
    assert make_run_id("fmnist", "P3", 2, protocol_b=True) == "fmnist_P3B_s2"
    with pytest.raises(ValueError):
        make_run_id("svhn", "P1", 0)


def test_run_dir_and_yaml_roundtrip(tmp_path):
    d = make_run_dir("mnist_P1_s0", root=tmp_path)
    assert d.is_dir() and d.name == "mnist_P1_s0"
    cfg = {"a": np.float32(1.5), "b": (1, 2), "c": {"d": float("inf")}}
    save_yaml(cfg, d / "config.yaml")
    back = load_yaml(d / "config.yaml")
    assert back == {"a": 1.5, "b": [1, 2], "c": {"d": float("inf")}}


def test_write_csv_column_order_and_append(tmp_path):
    path = tmp_path / "x.csv"
    cols = ["run_id", "accuracy", "spikes_L3"]
    write_csv(path, [{"accuracy": 0.5, "run_id": "r"}], cols)
    write_csv(path, [{"run_id": "s", "accuracy": float("nan"), "spikes_L3": None}], cols, append=True)
    rows = list(csv.reader(open(path)))
    assert rows == [cols, ["r", "0.5", ""], ["s", "", ""]]
    with pytest.raises(KeyError):
        write_csv(path, [{"bogus": 1}], cols)


# --------------------------------------------------------------------------- git hash without git
def _fake_repo(tmp_path, head, refs=None, packed=None):
    g = tmp_path / ".git"
    g.mkdir()
    (g / "HEAD").write_text(head + "\n")
    for ref, h in (refs or {}).items():
        (g / ref).parent.mkdir(parents=True, exist_ok=True)
        (g / ref).write_text(h + "\n")
    if packed:
        (g / "packed-refs").write_text("# pack-refs with: peeled fully-peeled sorted\n" + packed + "\n")
    return tmp_path


H = "f7b74a8" + "0" * 33


def test_git_hash_from_files_branch_ref(tmp_path):
    from src.utils import git_hash_from_files
    repo = _fake_repo(tmp_path, "ref: refs/heads/phase-02-engine", refs={"refs/heads/phase-02-engine": H})
    assert git_hash_from_files(repo) == H


def test_git_hash_from_files_packed_and_detached(tmp_path):
    from src.utils import git_hash_from_files
    a = tmp_path / "a"
    a.mkdir()
    _fake_repo(a, "ref: refs/heads/main", packed=f"{H} refs/heads/main")
    assert git_hash_from_files(a) == H
    b = tmp_path / "b"
    b.mkdir()
    _fake_repo(b, H)
    assert git_hash_from_files(b) == H
    assert git_hash_from_files(tmp_path / "nowhere") is None


def test_git_hash_falls_back_when_git_cannot_run(tmp_path, monkeypatch):
    import subprocess
    from src import utils
    repo = _fake_repo(tmp_path, "ref: refs/heads/x", refs={"refs/heads/x": H})

    def no_git(*_a, **_k):
        raise OSError("git not found")
    monkeypatch.setattr(utils, "REPO_ROOT", repo)
    monkeypatch.setattr(subprocess, "run", no_git)
    assert utils.git_hash() == f"{H}-nodirtycheck"
    assert utils.git_hash(short=True) == "f7b74a8-nodirtycheck"

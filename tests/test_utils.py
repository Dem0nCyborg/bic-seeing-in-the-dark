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
    assert load_config("fmnist", "P1")["training"]["max_epochs"] == 15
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

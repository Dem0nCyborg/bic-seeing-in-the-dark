"""Training and evaluation engine tests on tiny synthetic data (CPU, no downloads)."""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src import lowlight
from src.evaluate import EVAL_COLUMNS, evaluate_run, preds_key
from src.train import train_run
from src.utils import load_yaml

PLAN_EVAL_COLUMNS = (
    "run_id, dataset, pipeline, model, encoding, seed, T, photons, sigma_read, norm_eval, "
    "accuracy, n_images, "
    "input_spikes_per_img, spikes_L1, spikes_L2, spikes_L3, spikes_out, spikes_per_img, "
    "synops_per_img, macs_per_img, frontend_macs_per_img, "
    "energy_body_pJ, energy_frontend_pJ, energy_total_pJ"
)


def _toy_images(n, seed):
    """Two easy classes: bright left half (0) vs bright right half (1), plus noise."""
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % 2
    img = torch.rand(n, 1, 28, 28, generator=g) * 0.2
    img[y == 0, :, :, :14] += 0.7
    img[y == 1, :, :, 14:] += 0.7
    return img.clamp(0, 1), y.long()


def _toy_data(n_train=64, n_val=32):
    xtr, ytr = _toy_images(n_train, 0)
    xva, yva = _toy_images(n_val, 1)
    return {"train": (lowlight.clean_counts(xtr), ytr), "val": (lowlight.clean_counts(xva), yva)}


def _toy_test_fn(n=40):
    img, y = _toy_images(n, 2)

    def get(p, r):
        rng = np.random.default_rng([99, lowlight.level_index(p), int(r)])
        return lowlight.simulate(img, p, r, rng), y
    return get


def _quiet(*_a, **_k):
    pass


def test_eval_columns_match_plan_exactly():
    assert EVAL_COLUMNS == [c.strip() for c in PLAN_EVAL_COLUMNS.split(",")]


def test_preds_key_format():
    assert preds_key(math.inf, 0, "global") == "pinf_r0_global"
    assert preds_key(3, 1, "local") == "p3_r1_local"
    assert preds_key(1000, 0, "fixed") == "p1000_r0_fixed"


@pytest.mark.parametrize("pid,n_rows", [("P1", 30), ("P2", 15), ("P5", 30)])
def test_train_then_evaluate_writes_schema(tmp_path, pid, n_rows):
    cfg = train_run("mnist", pid, 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=2,
                    data=_toy_data(), log=_quiet)
    run_dir = tmp_path / f"mnist_{pid}_s0"
    assert cfg["run"]["status"] == "complete"
    assert (run_dir / "model.pt").exists() and not (run_dir / "last.pt").exists()

    log = pd.read_csv(run_dir / "train_log.csv")
    assert list(log.columns) == ["epoch", "train_loss", "train_acc", "val_acc", "epoch_time_s"]
    assert log["epoch"].tolist() == [1, 2]

    saved = load_yaml(run_dir / "config.yaml")
    assert saved["run"]["git_commit"] and saved["env"]["torch"]
    assert saved["retina"]["status"] in ("UNTUNED", "FROZEN")
    assert saved["snn"]["loss"] == "ce_rate_loss"

    evaluate_run(run_dir, torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    df = pd.read_csv(run_dir / "eval.csv", keep_default_na=False)
    assert list(df.columns) == EVAL_COLUMNS
    assert len(df) == n_rows
    df = pd.read_csv(run_dir / "eval.csv")
    assert set(df["norm_eval"]) == ({"global", "fixed"} if n_rows == 30 else {"global"})
    clean = df[np.isinf(df["photons"].astype(float))]
    assert (clean["sigma_read"] == 0).all() and len(clean) == n_rows // 15
    assert df["accuracy"].between(0, 1).all() and (df["n_images"] == 40).all()

    if pid == "P5":
        assert (df["macs_per_img"] == 792_320).all()
        assert df[["input_spikes_per_img", "spikes_L1", "spikes_out", "synops_per_img", "T"]].isna().all().all()
        assert np.allclose(df["energy_body_pJ"], 792_320 * 4.6)
    else:
        assert (df["macs_per_img"] == 0).all() and (df["T"] == 25).all()
        assert df["spikes_L3"].isna().all()
        assert np.allclose(df["spikes_per_img"], df["spikes_L1"] + df["spikes_L2"] + df["spikes_out"])
        assert np.allclose(df["energy_body_pJ"], df["synops_per_img"] * 0.9)
    assert np.allclose(df["energy_total_pJ"], df["energy_body_pJ"] + df["energy_frontend_pJ"])

    preds = np.load(run_dir / "preds.npz")
    assert len(preds.files) == n_rows
    assert "pinf_r0_global" in preds.files and "p1_r1_global" in preds.files
    assert all(preds[k].dtype == np.int8 and preds[k].shape == (40,) for k in preds.files)


RETINA_TEST = {"retina": {"status": "TEST", "sigma_c": 1.0, "sigma_a": 6, "eps_rel": 0.03,
                          "gains": {"mnist": {"g": 4.0, "c_adapt": 3.0}}}}


@pytest.mark.parametrize("pid,norm,fe_macs", [("P3", "global", 784 * 169), ("P4", "local", 784 * (169 + 1371)),
                                               ("P6", "local", 784 * (169 + 1371)), ("P7", "local", 784 * 1371)])
def test_retina_train_then_evaluate(tmp_path, pid, norm, fe_macs):
    """Retina pipelines run through the unchanged train / evaluate engine (Phase 3)."""
    cfg = train_run("mnist", pid, 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
                    data=_toy_data(), overrides=RETINA_TEST, log=_quiet)
    assert cfg["retina"]["sigma_c"] == 1.0
    run_dir = tmp_path / f"mnist_{pid}_s0"
    evaluate_run(run_dir, torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    df = pd.read_csv(run_dir / "eval.csv")
    assert list(df.columns) == EVAL_COLUMNS and len(df) == 15
    assert set(df["norm_eval"]) == {norm}
    assert (df["frontend_macs_per_img"] == fe_macs).all()
    assert np.allclose(df["energy_frontend_pJ"], fe_macs * 4.6)
    assert df["accuracy"].between(0, 1).all()
    if pid == "P6":
        assert (df["macs_per_img"] == 792_320 + 2 * 172_800 - 172_800).all()  # conv1 has 2 input channels
    else:
        assert (df["spikes_per_img"] > 0).all()
    preds = np.load(run_dir / "preds.npz")
    assert f"pinf_r0_{norm}" in preds.files and f"p1_r1_{norm}" in preds.files


def test_evaluation_is_deterministic(tmp_path):
    train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
              data=_toy_data(), log=_quiet)
    run_dir = tmp_path / "mnist_P1_s0"
    evaluate_run(run_dir, torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    a = pd.read_csv(run_dir / "eval.csv")
    evaluate_run(run_dir, torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    b = pd.read_csv(run_dir / "eval.csv")
    pd.testing.assert_frame_equal(a, b)


def test_fixed_exposure_spikes_fall_with_light(tmp_path):
    train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
              data=_toy_data(), log=_quiet)
    rows = evaluate_run(tmp_path / "mnist_P1_s0", torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    fixed = [r for r in rows if r["norm_eval"] == "fixed" and r["sigma_read"] == 0]
    inp = [r["input_spikes_per_img"] for r in fixed]   # photons inf, 1000, ..., 1
    assert all(a >= b for a, b in zip(inp[1:], inp[2:]))
    assert inp[-1] < 0.05 * inp[0]


class _Crash(Exception):
    pass


def test_resume_matches_uninterrupted(tmp_path):
    full = tmp_path / "full"
    train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=full, max_epochs=3,
              data=_toy_data(), log=_quiet)

    part = tmp_path / "part"

    def crash_after_epoch_1(msg, *_a):
        if msg.startswith("  epoch  1"):
            raise _Crash

    with pytest.raises(_Crash):
        train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=part, max_epochs=3,
                  data=_toy_data(), log=crash_after_epoch_1)
    assert (part / "mnist_P1_s0" / "last.pt").exists()
    with pytest.raises(RuntimeError):  # unfinished run without --resume is refused
        train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=part, max_epochs=3,
                  data=_toy_data(), log=_quiet)
    cfg = train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=part, max_epochs=3,
                    data=_toy_data(), resume=True, log=_quiet)
    assert cfg["run"]["resumed_at_epoch"] == 2

    a = pd.read_csv(full / "mnist_P1_s0" / "train_log.csv").drop(columns="epoch_time_s")
    b = pd.read_csv(part / "mnist_P1_s0" / "train_log.csv").drop(columns="epoch_time_s")
    pd.testing.assert_frame_equal(a, b)
    sa = torch.load(full / "mnist_P1_s0" / "model.pt", weights_only=True)
    sb = torch.load(part / "mnist_P1_s0" / "model.pt", weights_only=True)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)


def test_complete_run_is_not_retrained(tmp_path):
    train_run("mnist", "P5", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
              data=_toy_data(), log=_quiet)
    msgs = []
    train_run("mnist", "P5", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
              data=_toy_data(), log=msgs.append)
    assert any("already complete" in m for m in msgs)


def test_early_stopping_patience(tmp_path):
    """lr = 0 -> validation never improves after epoch 1 -> stops after 1 + patience epochs."""
    cfg = train_run("mnist", "P5", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=20,
                    data=_toy_data(), overrides={"training": {"lr": 0.0}}, log=_quiet)
    assert cfg["run"]["epochs_trained"] == 6
    assert cfg["run"]["best_epoch"] == 1 and cfg["run"]["stopped_early"] is True


def test_cnn_learns_toy_task(tmp_path):
    cfg = train_run("mnist", "P5", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=5,
                    data=_toy_data(128, 64), log=_quiet)
    assert cfg["run"]["best_val_acc"] >= 0.9


def test_membrane_fallback_loss_runs(tmp_path):
    cfg = train_run("mnist", "P1", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
                    data=_toy_data(), overrides={"snn": {"loss": "membrane_ce"}}, log=_quiet)
    assert cfg["snn"]["loss"] == "membrane_ce" and cfg["run"]["status"] == "complete"

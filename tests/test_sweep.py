"""Sweep, run-status and results-collection tests (Phase 4; CPU, synthetic data, no downloads)."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collect_results  # noqa: E402
import sweep  # noqa: E402
from src.evaluate import EVAL_COLUMNS, evaluate_run  # noqa: E402
from src.train import train_run  # noqa: E402
from src.utils import load_yaml, save_yaml  # noqa: E402
from test_train_eval import _quiet, _toy_data, _toy_test_fn  # noqa: E402

SMALL = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]


def test_run_list_is_the_42_phase4_runs():
    runs = sweep.run_list(["mnist", "fmnist"], SMALL, [0, 1, 2])
    ids = [f"{d}_{p}_s{s}" for d, p, s in runs]
    assert len(ids) == 42 == len(set(ids))
    assert ids[:4] == ["mnist_P1_s0", "mnist_P1_s1", "mnist_P1_s2", "mnist_P2_s0"]
    assert ids[-1] == "fmnist_P7_s2"


def test_expected_rows_match_the_plan():
    assert collect_results.expected_rows(["mnist", "fmnist"], [0, 1, 2]) == 810  # 42*15 + 12*15
    assert collect_results.expected_rows(["mnist"], [0, 1, 2]) == 405
    # CIFAR: compressed track P1, P3, P4, P5, P6 -> 15 runs * 15 + (P1, P5 fixed) 6 * 15
    assert collect_results.expected_rows(["cifar10g"], [0, 1, 2], track="compressed") == 315
    assert collect_results.core_pipelines("cifar10g", "standard") == SMALL
    assert sweep.expected_eval_rows("P1") == 30 and sweep.expected_eval_rows("P4") == 15


def test_run_status_goes_missing_partial_trained_complete(tmp_path):
    rd = tmp_path / "mnist_P5_s0"
    assert sweep.run_status(rd) == "missing"
    train_run("mnist", "P5", 0, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
              data=_toy_data(), log=_quiet)
    assert sweep.run_status(rd) == "trained"
    evaluate_run(rd, torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    assert sweep.run_status(rd) == "complete"

    cfg = load_yaml(rd / "config.yaml")
    cfg["run"]["status"] = "running"
    save_yaml(cfg, rd / "config.yaml")
    assert sweep.run_status(rd) == "partial"
    cfg["run"]["status"] = "complete"
    del cfg["evaluation_run"]  # retrained after the evaluation -> must be evaluated again
    save_yaml(cfg, rd / "config.yaml")
    assert sweep.run_status(rd) == "trained"


def test_collect_concatenates_runs_in_order(tmp_path):
    for pid, seed in (("P2", 1), ("P1", 0), ("P2", 0)):
        train_run("mnist", pid, seed, device=torch.device("cpu"), runs_dir=tmp_path, max_epochs=1,
                  data=_toy_data(), log=_quiet)
        evaluate_run(tmp_path / f"mnist_{pid}_s{seed}", torch.device("cpu"), data_fn=_toy_test_fn(), log=_quiet)
    (tmp_path / "not_a_run").mkdir()
    df = collect_results.collect(tmp_path)
    assert list(df.columns) == EVAL_COLUMNS
    assert len(df) == 30 + 15 + 15
    assert list(dict.fromkeys(df["run_id"])) == ["mnist_P1_s0", "mnist_P2_s0", "mnist_P2_s1"]
    raw = pd.read_csv(tmp_path / "mnist_P2_s1" / "eval.csv", dtype=str, keep_default_na=False)
    assert df[df.run_id == "mnist_P2_s1"].reset_index(drop=True).equals(raw)  # cells copied unchanged

    out = tmp_path / "metrics_all.csv"
    assert collect_results.main(["--runs-dir", str(tmp_path), "--out", str(out)]) == 0
    assert pd.read_csv(out, dtype=str, keep_default_na=False).equals(df)


def test_runlist_file_and_array_script(tmp_path):
    runs = sweep.run_list(["fmnist"], ["P4", "P5"], [2])
    path = tmp_path / "list.txt"
    sweep.write_runlist(runs, path)
    assert path.read_text() == "fmnist P4 2\nfmnist P5 2\n"
    script = ROOT / sweep.ARRAY_SCRIPT
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    assert "--resume" in script.read_text()


def test_sweep_dry_run_reports_pending(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sweep, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(sweep, "git_dirty", lambda: False)
    monkeypatch.setattr(sweep, "datasets_ready", lambda ds: [])
    assert sweep.main(["--datasets", "mnist", "fmnist", "--pipelines", *SMALL, "--slurm", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "42 runs: 0 complete, 0 trained, 0 partial, 42 missing" in out
    assert "--array=0-41" in out and "--partition=gpu" in out and "--constraint=ampere|adalovelace" in out


def test_sweep_refuses_a_dirty_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(sweep, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(sweep, "git_dirty", lambda: True)
    assert sweep.main(["--datasets", "mnist", "--pipelines", "P1", "--slurm"]) == 2

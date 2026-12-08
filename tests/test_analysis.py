"""Tests for src/analysis.py (plan §2.2 Metrics, Phase 7). CPU; the data-marked test needs the test labels."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src import analysis as an
from src.utils import RESULTS_DIR, RUNS_DIR

X = np.log10(np.array(an.DIM_LEVELS, dtype=float))


def test_auc_weights_sum_to_one_and_constant_curve():
    assert an.AUC_W.sum() == pytest.approx(1.0, abs=1e-12)
    assert an.robustness_auc(np.full(7, 0.83)) == pytest.approx(0.83, abs=1e-12)


def test_auc_matches_numpy_trapezoid():
    rng = np.random.default_rng(1)
    acc = rng.uniform(0.1, 1.0, size=7)
    expected = np.trapezoid(acc[::-1], X[::-1]) / 3.0
    assert an.robustness_auc(acc) == pytest.approx(expected, abs=1e-12)


def test_auc_linear_in_x():
    acc = 0.5 + 0.1 * X                       # mean over x in [0, 3] = 0.5 + 0.1 * 1.5
    assert an.robustness_auc(acc) == pytest.approx(0.65, abs=1e-12)


def test_score_never_below_is_one():
    s, f = an.robustness_score(0.9, np.full(7, 0.85))
    assert float(s) == 1.0 and int(f) == 1


def test_score_below_at_1000_is_flagged():
    s, f = an.robustness_score(0.9, np.array([0.5, 0.5, 0.4, 0.3, 0.2, 0.1, 0.1]))
    assert float(s) == 1000.0 and int(f) == 2


def test_score_interpolates_in_log10_photons():
    acc = np.array([1.0, 1.0, 0.95, 0.80, 0.5, 0.3, 0.1])     # threshold 0.9 crossed between 100 and 30
    s, f = an.robustness_score(1.0, acc)
    t = (0.95 - 0.9) / (0.95 - 0.80)
    x = 2.0 + t * (math.log10(30) - 2.0)
    assert float(s) == pytest.approx(10 ** x, rel=1e-12) and int(f) == 0
    assert 30 < float(s) < 100


def test_score_threshold_equal_is_not_below():
    acc = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    s, f = an.robustness_score(1.0, acc)
    assert float(s) == 1.0 and int(f) == 1


def test_score_vectorised_matches_scalar():
    rng = np.random.default_rng(2)
    clean = rng.uniform(0.5, 1.0, size=50)
    acc = np.sort(rng.uniform(0.0, 1.0, size=(50, 7)), axis=1)[:, ::-1] * clean[:, None] * 1.05
    s, f = an.robustness_score(clean, acc)
    for i in range(50):
        si, fi = an.robustness_score(clean[i], acc[i])
        assert float(si) == pytest.approx(float(s[i])) and int(fi) == int(f[i])


def test_holm_known_example():
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(an.holm(p), [0.03, 0.06, 0.06, 0.02])


def test_holm_ignores_nan_and_caps_at_one():
    out = an.holm([0.5, np.nan, 0.6])
    assert np.isnan(out[1]) and out[0] == 1.0 and out[2] == 1.0


def test_bootstrap_pvalue():
    b = 1000
    assert an.bootstrap_pvalue(np.ones(b)) == pytest.approx(2 / (b + 1))
    assert an.bootstrap_pvalue(np.zeros(b)) == 1.0
    sym = np.concatenate([-np.ones(b // 2), np.ones(b // 2)])
    assert an.bootstrap_pvalue(sym) == 1.0


def test_bootstrap_means_reproducible_and_column_independent():
    rng = np.random.default_rng(3)
    v = rng.integers(0, 2, size=(400, 5)).astype(float)
    a = an.bootstrap_means(v, n_boot=300, seed=0, chunk=100)
    b = an.bootstrap_means(v[:, [1, 3]], n_boot=300, seed=0, chunk=100)
    np.testing.assert_array_equal(a[:, [1, 3]], b)
    np.testing.assert_array_equal(a, an.bootstrap_means(v, n_boot=300, seed=0, chunk=100))
    assert a.shape == (300, 5)
    np.testing.assert_allclose(a.mean(axis=0), v.mean(axis=0), atol=0.02)


def test_bootstrap_means_resample_with_replacement():
    v = np.arange(10, dtype=float)[:, None]
    m = an.bootstrap_means(v, n_boot=2000, seed=0)
    assert m.std() > 0 and m.min() >= 0 and m.max() <= 9
    assert m.mean() == pytest.approx(4.5, abs=0.1)


def test_per_image_auc_mean_equals_auc_of_mean_curve():
    rng = np.random.default_rng(4)
    c = rng.integers(0, 2, size=(1000, 7)).astype(float)
    per_image = an.robustness_auc(c)
    assert per_image.mean() == pytest.approx(an.robustness_auc(c.mean(axis=0)), abs=1e-12)


def test_ci_of_identical_pipelines_is_zero():
    rng = np.random.default_rng(5)
    c = rng.integers(0, 2, size=(500, 8)).astype(float)
    boot = an.bootstrap_means(np.concatenate([c, c], axis=1), n_boot=200).reshape(200, 2, 8)
    d = an.pooled_stats(boot[:, 0])["auc_abs"] - an.pooled_stats(boot[:, 1])["auc_abs"]
    lo, hi = an.percentile_ci(d)
    assert lo == 0 and hi == 0 and an.bootstrap_pvalue(d) == 1.0


# ---------------------------------------------------------------- committed results (CPU, no data)
@pytest.fixture(scope="module")
def committed():
    if not (RESULTS_DIR / "summary_robustness.csv").exists():
        pytest.skip("results/summary_robustness.csv not generated yet")
    df = an.load_metrics()
    return df, an.robustness_runs(df)


def test_runs_table_matches_committed(committed):
    df, runs = committed
    saved = pd.read_csv(RESULTS_DIR / "robustness_runs.csv", keep_default_na=False)
    assert len(saved) == len(runs)
    for col in ("clean_acc", "robustness_score", "auc_abs", "auc_rel"):
        np.testing.assert_allclose(saved[col].astype(float), runs[col], rtol=1e-5)
    assert list(saved.score_flag) == list(runs.score_flag)


def test_summary_seed_stats_match_committed(committed):
    df, runs = committed
    fresh = an.summarize(df, runs)
    saved = pd.read_csv(RESULTS_DIR / "summary_robustness.csv")
    assert len(saved) == len(fresh)
    for col in ("clean_acc_mean", "clean_acc_std", "score_mean", "auc_abs_mean", "auc_abs_std", "auc_rel_mean"):
        np.testing.assert_allclose(saved[col], fresh[col], rtol=1e-5)
    has_ci = saved.auc_abs_ci_lo.notna()
    assert has_ci.all()
    assert (saved.auc_abs_ci_lo <= saved.auc_abs_mean + 1e-9).all()
    assert (saved.auc_abs_mean <= saved.auc_abs_ci_hi + 1e-9).all()


def test_stats_holm_and_ci_consistent(committed):
    stats = pd.read_csv(RESULTS_DIR / "stats_comparisons.csv", dtype={"photons": str})
    for ds, g in stats.groupby("dataset"):
        np.testing.assert_allclose(an.holm(g.p_boot.to_numpy()), g.p_holm.to_numpy(), rtol=1e-5, equal_nan=True)
    b = stats[stats.n_boot > 0]
    assert ((b.ci_lo <= b["diff"] + 1e-9) & (b["diff"] <= b.ci_hi + 1e-9)).all()
    assert set(stats.comparison) >= {"P4-P3", "P7-P1", "P3-P1", "P4-P6", "P4-P5", "P1fixed-P1", "P5fixed-P5"}
    assert not ((stats.dataset == "cifar10g") & (stats.comparison == "P7-P1")).any()


@pytest.mark.data
def test_preds_reproduce_eval_accuracy():
    df = an.load_metrics()
    for ds in ("mnist", "cifar10g"):
        if not (df.dataset == ds).any():
            continue
        labels = an.test_labels(ds)
        curves = an.correctness_curves(ds, [("P1", "global")], labels, RUNS_DIR)
        for r in (0, 1):
            expected = []
            for p in an.LEVELS:
                rr = 0 if math.isinf(p) else r
                v = df[(df.dataset == ds) & (df.pipeline == "P1") & (df.norm_eval == "global")
                       & (df.photons_f == p) & (df.sigma_read == rr)].accuracy
                expected.append(v.mean())
            np.testing.assert_allclose(curves[("P1", "global", r)].mean(axis=0), expected, atol=1e-9)

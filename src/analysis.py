"""Robustness score and AUC, paired bootstrap statistics (plan §2.2 Metrics, Phase 7).

    python -m src.analysis [--n-boot 10000] [--no-bootstrap]

Writes
  results/robustness_runs.csv     one row per (run, norm_eval, sigma_read): clean accuracy,
                                  robustness score, AUC_abs, AUC_rel (from results/metrics_all.csv)
  results/summary_robustness.csv  the same per pipeline: mean and std over seeds, plus 95 % bootstrap
                                  CIs over test images (seed-pooled curve) for AUC_abs, AUC_rel and
                                  the robustness score
  results/stats_comparisons.csv   the comparison family (RQ1-RQ3, overall, fixed vs global): paired
                                  bootstrap differences with 95 % percentile CIs, bootstrap p-values
                                  and Holm-adjusted p-values within each dataset; spikes and energy
                                  differences from the seed means

Definitions (plan §2.2):
  * Dim levels L = 1000, 300, 100, 30, 10, 3, 1 photons; x = log10(photons).
  * AUC_abs = trapezoid area of accuracy over x for the dim levels, divided by 3 (the x range), i.e. the
    mean accuracy over the log light range. AUC_rel = AUC_abs / clean accuracy.
  * Robustness score: scanning from 1000 down to 1, the first level where accuracy < 0.9 x clean,
    linearly interpolated in x between that level and the one before it. 1 ("<= 1", flag ``le_1``) if
    it never falls below; 1000 with flag ``below_at_1000`` if it is already below at 1000.
    Lower is more robust.

Paired bootstrap (needs ``runs/*/preds.npz`` and the test labels, i.e. the dataset download):
  * Per-image correctness for every run and light level, averaged over the 3 seeds.
  * One set of 10,000 resamples of the test images per dataset (``np.random.default_rng(0)``), shared
    by every statistic of that dataset, so all comparisons are paired on the same images.
  * Every statistic is computed on each resample from the resampled mean accuracy curves: per-image
    AUC uses the same trapezoid weights, so the mean per-image AUC equals the AUC of the mean curve.
  * 95 % percentile CI; two-sided bootstrap p = min(1, 2 min((#{d* <= 0} + 1), (#{d* >= 0} + 1)) / (B + 1)).
  * Holm correction over all bootstrap p-values of one dataset.
Spikes and energy are only stored as per-run means (eval.csv), so their differences are reported as
seed means and seed standard deviations without a bootstrap CI.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.pipelines import eval_norm_modes
from src.utils import DATASETS, RESULTS_DIR, RUNS_DIR

DIM_LEVELS = (1000, 300, 100, 30, 10, 3, 1)
LEVELS = (math.inf,) + DIM_LEVELS                       # curve column order: clean, 1000, ..., 1
X_DIM = np.log10(np.asarray(DIM_LEVELS, dtype=np.float64))
X_RANGE = float(X_DIM[0] - X_DIM[-1])                     # = 3
SCORE_FRACTION = 0.9
N_BOOT = 10_000
BOOT_SEED = 0
ALPHA = 0.05
SEEDS = (0, 1, 2)
SIGMA_READS = (0, 1)

# (rq, comparison label, (pipeline A, norm A), (pipeline B, norm B), extra seed-mean metrics)
COMPARISONS = (
    ("RQ1", "P4-P3", ("P4", "local"), ("P3", "global"), ()),
    ("RQ1", "P7-P1", ("P7", "local"), ("P1", "global"), ()),
    ("RQ2", "P3-P1", ("P3", "global"), ("P1", "global"), ("input_spikes_per_img", "spikes_per_img",
                                                          "synops_per_img", "energy_total_pJ")),
    ("RQ3", "P4-P6", ("P4", "local"), ("P6", "local"), ("energy_body_pJ", "energy_frontend_pJ",
                                                        "energy_total_pJ")),
    ("overall", "P4-P5", ("P4", "local"), ("P5", "global"), ("energy_body_pJ", "energy_frontend_pJ",
                                                             "energy_total_pJ")),
    ("normalization", "P1fixed-P1", ("P1", "fixed"), ("P1", "global"), ()),
    ("normalization", "P5fixed-P5", ("P5", "fixed"), ("P5", "global"), ()),
)
SEED_MEAN_LEVELS = (math.inf, 10)                         # Fig 5 levels for spikes / energy rows

RUNS_COLUMNS = ["run_id", "dataset", "pipeline", "model", "encoding", "seed", "norm_eval", "sigma_read",
                "clean_acc", "robustness_score", "score_flag", "auc_abs", "auc_rel"]
SUMMARY_COLUMNS = [
    "dataset", "pipeline", "model", "encoding", "norm_eval", "sigma_read", "n_seeds",
    "clean_acc_mean", "clean_acc_std", "acc_10ph_mean", "acc_10ph_std", "acc_1ph_mean", "acc_1ph_std",
    "score_mean", "score_std", "log10_score_mean", "log10_score_std", "score_flags",
    "auc_abs_mean", "auc_abs_std", "auc_abs_ci_lo", "auc_abs_ci_hi",
    "auc_rel_mean", "auc_rel_std", "auc_rel_ci_lo", "auc_rel_ci_hi",
    "score_pooled", "score_pooled_ci_lo", "score_pooled_ci_hi",
]
STATS_COLUMNS = [
    "dataset", "rq", "comparison", "a", "b", "metric", "photons", "sigma_read",
    "a_value", "b_value", "a_std", "b_std", "diff", "ratio", "ci_lo", "ci_hi",
    "p_boot", "p_holm", "significant", "n_images", "n_boot", "method",
]


# --------------------------------------------------------------------------- core metrics
def auc_weights() -> np.ndarray:
    """Trapezoid weights over x = log10(photons) for the dim levels, divided by the x range (sum = 1)."""
    dx = -np.diff(X_DIM)                                  # positive spacings
    w = np.zeros(len(X_DIM))
    w[:-1] += dx / 2
    w[1:] += dx / 2
    return w / X_RANGE


AUC_W = auc_weights()


def robustness_auc(acc_dim) -> np.ndarray:
    """AUC_abs for accuracies at the dim levels (last axis = 1000 ... 1)."""
    acc_dim = np.asarray(acc_dim, dtype=np.float64)
    if acc_dim.shape[-1] != len(DIM_LEVELS):
        raise ValueError(f"expected {len(DIM_LEVELS)} dim levels on the last axis, got {acc_dim.shape}")
    return acc_dim @ AUC_W


def robustness_score(clean_acc, acc_dim, fraction: float = SCORE_FRACTION) -> tuple[np.ndarray, np.ndarray]:
    """Robustness score (photons) and flag code, vectorised over leading axes.

    flag code: 0 = crossed between two levels, 1 = never below the threshold (score 1, "<= 1"),
    2 = already below at 1000 photons (score 1000, flagged).
    """
    clean = np.asarray(clean_acc, dtype=np.float64)
    acc = np.asarray(acc_dim, dtype=np.float64)
    thr = fraction * clean[..., None]
    below = acc < thr                                      # [..., 7]
    any_below = below.any(axis=-1)
    first = np.where(any_below, below.argmax(axis=-1), 0)
    score_x = np.full(clean.shape, X_DIM[-1])             # default: never below -> 1 photon
    flag = np.where(any_below, 0, 1)
    at_first = any_below & (first == 0)
    score_x = np.where(at_first, X_DIM[0], score_x)
    flag = np.where(at_first, 2, flag)
    mid = any_below & (first > 0)
    if np.any(mid):
        i = np.where(mid, first, 1)
        a_prev = np.take_along_axis(acc, (i - 1)[..., None], axis=-1)[..., 0]
        a_cur = np.take_along_axis(acc, i[..., None], axis=-1)[..., 0]
        t = np.divide(a_prev - thr[..., 0], a_prev - a_cur, out=np.zeros_like(a_prev),
                      where=(a_prev - a_cur) != 0)
        x = X_DIM[i - 1] + t * (X_DIM[i] - X_DIM[i - 1])
        score_x = np.where(mid, x, score_x)
    return 10.0 ** score_x, flag


FLAG_NAMES = {0: "", 1: "le_1", 2: "below_at_1000"}


def holm(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1); NaNs are ignored."""
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[ok], kind="stable")]
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out[order] = np.minimum(adj, 1.0)
    return out


def bootstrap_pvalue(boot: np.ndarray) -> np.ndarray:
    """Two-sided bootstrap p-value of H0: statistic = 0 (axis 0 = resamples)."""
    boot = np.asarray(boot, dtype=np.float64)
    b = boot.shape[0]
    le = (boot <= 0).sum(axis=0)
    ge = (boot >= 0).sum(axis=0)
    return np.minimum(1.0, 2.0 * (np.minimum(le, ge) + 1) / (b + 1))


def bootstrap_means(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                    chunk: int = 500) -> np.ndarray:
    """Column means of ``values`` [N, K] over ``n_boot`` resamples of its rows -> [n_boot, K].

    Resample b draws N row indices with replacement from ``np.random.default_rng(seed)`` (drawn in
    chunks of ``chunk`` resamples, so the result does not depend on K: same seed and N give the same
    resamples for any set of columns).
    """
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    n, k = v.shape
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, k), dtype=np.float64)
    for start in range(0, n_boot, chunk):
        c = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(c, n))
        flat = (idx + (np.arange(c) * n)[:, None]).ravel()
        w = np.bincount(flat, minlength=c * n).reshape(c, n).astype(np.float64)
        out[start:start + c] = (w @ v) / n
    return out


def percentile_ci(boot: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return lo, hi


# --------------------------------------------------------------------------- loading
def photons_str(p: float) -> str:
    return "inf" if math.isinf(p) else str(int(p))


def preds_key(photons: float, sigma_read: int, norm: str) -> str:
    return f"p{photons_str(photons)}_r{int(sigma_read)}_{norm}"


def load_metrics(path: str | Path = RESULTS_DIR / "metrics_all.csv") -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"photons": str})
    df["photons_f"] = df["photons"].map(float)
    return df


def run_curve(df_run: pd.DataFrame, norm: str, sigma_read: int, column: str = "accuracy") -> np.ndarray:
    """[8] values (clean, 1000 ... 1) of ``column`` for one run; clean is always the sigma_read 0 row."""
    sub = df_run[df_run.norm_eval == norm]
    vals = []
    for p in LEVELS:
        r = 0 if math.isinf(p) else sigma_read
        row = sub[(sub.photons_f == p) & (sub.sigma_read == r)]
        if len(row) != 1:
            raise ValueError(f"{df_run.run_id.iloc[0]}: expected one row for {p} ph, r{r}, {norm}; got {len(row)}")
        vals.append(float(row[column].iloc[0]))
    return np.asarray(vals)


def groups_for(df: pd.DataFrame, dataset: str) -> list[tuple[str, str]]:
    """(pipeline, norm_eval) groups present for a dataset, in pipeline order."""
    pids = sorted(set(df.loc[df.dataset == dataset, "pipeline"]), key=lambda p: int(p[1:]))
    return [(p, m) for p in pids for m in eval_norm_modes(p)]


# --------------------------------------------------------------------------- per run / summary
def robustness_runs(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, rid), g in df.groupby(["dataset", "run_id"], sort=False):
        pid = g.pipeline.iloc[0]
        for norm in eval_norm_modes(pid):
            for r in SIGMA_READS:
                curve = run_curve(g, norm, r)
                auc = float(robustness_auc(curve[1:]))
                score, flag = robustness_score(curve[0], curve[1:])
                rows.append({
                    "run_id": rid, "dataset": ds, "pipeline": pid, "model": g.model.iloc[0],
                    "encoding": g.encoding.iloc[0], "seed": int(g.seed.iloc[0]), "norm_eval": norm,
                    "sigma_read": r, "clean_acc": curve[0], "robustness_score": float(score),
                    "score_flag": FLAG_NAMES[int(flag)], "auc_abs": auc, "auc_rel": auc / curve[0],
                })
    out = pd.DataFrame(rows, columns=RUNS_COLUMNS)
    order = {d: i for i, d in enumerate(DATASETS)}
    return out.sort_values(["dataset", "pipeline", "norm_eval", "sigma_read", "seed"],
                           key=lambda s: s.map(order) if s.name == "dataset" else
                           (s.map(lambda p: int(p[1:])) if s.name == "pipeline" else s),
                           kind="stable").reset_index(drop=True)


def _std(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def summarize(df: pd.DataFrame, runs: pd.DataFrame, boot: Mapping | None = None) -> pd.DataFrame:
    """Mean and std over seeds per (dataset, pipeline, norm_eval, sigma_read), plus bootstrap CIs.

    ``boot[(dataset, pipeline, norm, sigma_read)]`` = dict with ``auc_abs``, ``auc_rel``, ``score``
    (point estimate, ci_lo, ci_hi) from the seed-pooled bootstrap; missing -> NaN.
    """
    rows = []
    for ds in [d for d in DATASETS if (df.dataset == d).any()]:
        for pid, norm in groups_for(df, ds):
            for r in SIGMA_READS:
                rr = runs[(runs.dataset == ds) & (runs.pipeline == pid) & (runs.norm_eval == norm)
                          & (runs.sigma_read == r)]
                sub = df[(df.dataset == ds) & (df.pipeline == pid) & (df.norm_eval == norm)]
                acc10 = sub[(sub.photons_f == 10) & (sub.sigma_read == r)].accuracy
                acc1 = sub[(sub.photons_f == 1) & (sub.sigma_read == r)].accuracy
                flags = sorted(set(f for f in rr.score_flag if f))
                b = (boot or {}).get((ds, pid, norm, r), {})
                nan3 = (np.nan, np.nan, np.nan)
                ba, brel, bs = b.get("auc_abs", nan3), b.get("auc_rel", nan3), b.get("score", nan3)
                rows.append({
                    "dataset": ds, "pipeline": pid, "model": rr.model.iloc[0], "encoding": rr.encoding.iloc[0],
                    "norm_eval": norm, "sigma_read": r, "n_seeds": len(rr),
                    "clean_acc_mean": rr.clean_acc.mean(), "clean_acc_std": _std(rr.clean_acc),
                    "acc_10ph_mean": acc10.mean(), "acc_10ph_std": _std(acc10),
                    "acc_1ph_mean": acc1.mean(), "acc_1ph_std": _std(acc1),
                    "score_mean": rr.robustness_score.mean(), "score_std": _std(rr.robustness_score),
                    "log10_score_mean": np.log10(rr.robustness_score).mean(),
                    "log10_score_std": _std(np.log10(rr.robustness_score)),
                    "score_flags": ";".join(f"{f}x{int((rr.score_flag == f).sum())}" for f in flags),
                    "auc_abs_mean": rr.auc_abs.mean(), "auc_abs_std": _std(rr.auc_abs),
                    "auc_abs_ci_lo": ba[1], "auc_abs_ci_hi": ba[2],
                    "auc_rel_mean": rr.auc_rel.mean(), "auc_rel_std": _std(rr.auc_rel),
                    "auc_rel_ci_lo": brel[1], "auc_rel_ci_hi": brel[2],
                    "score_pooled": bs[0], "score_pooled_ci_lo": bs[1], "score_pooled_ci_hi": bs[2],
                })
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# --------------------------------------------------------------------------- bootstrap
def test_labels(dataset: str) -> np.ndarray:
    from src.data import get_dataset_numpy

    return get_dataset_numpy(dataset, "test")[1].astype(np.int64)


def correctness_curves(dataset: str, groups: Iterable[tuple[str, str]], labels: np.ndarray,
                       runs_dir: Path = RUNS_DIR, seeds: Sequence[int] = SEEDS) -> dict:
    """Seed-averaged per-image correctness [N, 8] (clean, 1000 ... 1) per (pipeline, norm, sigma_read)."""
    out = {}
    for pid, norm in groups:
        acc = {r: np.zeros((len(labels), len(LEVELS))) for r in SIGMA_READS}
        for s in seeds:
            z = np.load(Path(runs_dir) / f"{dataset}_{pid}_s{s}" / "preds.npz")
            for r in SIGMA_READS:
                for j, p in enumerate(LEVELS):
                    key = preds_key(p, 0 if math.isinf(p) else r, norm)
                    acc[r][:, j] += (z[key].astype(np.int64) == labels)
        for r in SIGMA_READS:
            out[(pid, norm, r)] = acc[r] / len(seeds)
    return out


def bootstrap_dataset(dataset: str, df: pd.DataFrame, labels: np.ndarray, n_boot: int = N_BOOT,
                      seed: int = BOOT_SEED, runs_dir: Path = RUNS_DIR):
    """Bootstrap all seed-pooled accuracy curves of one dataset at once.

    Returns (keys, full [K, 8] curve means, boot [n_boot, K, 8]) with keys = (pipeline, norm, r).
    """
    groups = groups_for(df, dataset)
    curves = correctness_curves(dataset, groups, labels, runs_dir)
    keys = list(curves)
    mat = np.concatenate([curves[k] for k in keys], axis=1)            # [N, K*8]
    full = mat.mean(axis=0).reshape(len(keys), len(LEVELS))
    boot = bootstrap_means(mat, n_boot=n_boot, seed=seed).reshape(n_boot, len(keys), len(LEVELS))
    return keys, full, boot


def pooled_stats(curve: np.ndarray) -> dict:
    """AUC_abs, AUC_rel, robustness score of curve(s) [..., 8]."""
    auc = robustness_auc(curve[..., 1:])
    score, _ = robustness_score(curve[..., 0], curve[..., 1:])
    return {"auc_abs": auc, "auc_rel": auc / curve[..., 0], "score": score, "log10_score": np.log10(score)}


def group_cis(keys, full, boot) -> dict:
    out = {}
    for i, k in enumerate(keys):
        pf, pb = pooled_stats(full[i]), pooled_stats(boot[:, i])
        out[k] = {m: (float(pf[m]), *map(float, percentile_ci(pb[m]))) for m in ("auc_abs", "auc_rel", "score")}
    return out


def _seed_stat(runs: pd.DataFrame, ds: str, pid: str, norm: str, r: int, col: str) -> tuple[float, float]:
    v = runs[(runs.dataset == ds) & (runs.pipeline == pid) & (runs.norm_eval == norm) & (runs.sigma_read == r)][col]
    return float(v.mean()), _std(v)


def _seed_level(df: pd.DataFrame, ds: str, pid: str, norm: str, p: float, r: int, col: str):
    v = df[(df.dataset == ds) & (df.pipeline == pid) & (df.norm_eval == norm) & (df.photons_f == p)
           & (df.sigma_read == r)][col].astype(float)
    return float(v.mean()), _std(v)


def comparison_rows(dataset: str, df: pd.DataFrame, runs: pd.DataFrame, keys=None, full=None,
                    boot=None) -> list[dict]:
    present = set(df.loc[df.dataset == dataset, "pipeline"])
    kidx = {k: i for i, k in enumerate(keys)} if keys is not None else {}
    n_img = int(df.loc[df.dataset == dataset, "n_images"].iloc[0])
    rows = []
    for rq, label, (pa, na), (pb, nb), extra in COMPARISONS:
        if pa not in present or pb not in present:
            continue
        base = {"dataset": dataset, "rq": rq, "comparison": label, "a": f"{pa} ({na})", "b": f"{pb} ({nb})"}

        def add(metric, photons, r, a_val, b_val, a_std, b_std, d_full=None, d_boot=None, method=""):
            row = dict(base, metric=metric, photons=photons, sigma_read=r, a_value=a_val, b_value=b_val,
                       a_std=a_std, b_std=b_std, diff=a_val - b_val if d_full is None else d_full,
                       ratio=(a_val / b_val) if b_val not in (0, 0.0) else np.nan,
                       ci_lo=np.nan, ci_hi=np.nan, p_boot=np.nan, p_holm=np.nan, significant="",
                       n_images=n_img, n_boot=0, method=method)
            if d_boot is not None:
                lo, hi = percentile_ci(d_boot)
                row.update(ci_lo=float(lo), ci_hi=float(hi), p_boot=float(bootstrap_pvalue(d_boot)),
                           n_boot=len(d_boot))
            rows.append(row)

        boot_ok = boot is not None
        for r in SIGMA_READS:
            if boot_ok:
                ia, ib = kidx[(pa, na, r)], kidx[(pb, nb, r)]
                sa_f, sb_f = pooled_stats(full[ia]), pooled_stats(full[ib])
                sa_b, sb_b = pooled_stats(boot[:, ia]), pooled_stats(boot[:, ib])
            for metric, col in (("auc_abs", "auc_abs"), ("log10_score", "robustness_score")):
                a_m, a_s = _seed_stat(runs, dataset, pa, na, r, col)
                b_m, b_s = _seed_stat(runs, dataset, pb, nb, r, col)
                if metric == "log10_score":
                    sel = lambda p, n: runs[(runs.dataset == dataset) & (runs.pipeline == p)  # noqa: E731
                                            & (runs.norm_eval == n) & (runs.sigma_read == r)].robustness_score
                    va, vb = np.log10(sel(pa, na)), np.log10(sel(pb, nb))
                    a_m, a_s, b_m, b_s = float(va.mean()), _std(va), float(vb.mean()), _std(vb)
                if boot_ok:
                    add(metric, "dim", r, float(sa_f[metric]), float(sb_f[metric]), a_s, b_s,
                        float(sa_f[metric] - sb_f[metric]), sa_b[metric] - sb_b[metric],
                        "paired bootstrap, seed-pooled curve")
                else:
                    add(metric, "dim", r, a_m, b_m, a_s, b_s, method="seed means (no bootstrap)")
            if r == 0:
                for j, p in enumerate(LEVELS):
                    a_m, a_s = _seed_level(df, dataset, pa, na, p, 0, "accuracy")
                    b_m, b_s = _seed_level(df, dataset, pb, nb, p, 0, "accuracy")
                    if boot_ok:
                        add("accuracy", photons_str(p), 0, float(full[ia, j]), float(full[ib, j]), a_s, b_s,
                            float(full[ia, j] - full[ib, j]), boot[:, ia, j] - boot[:, ib, j],
                            "paired bootstrap, seed-averaged per-image correctness")
                    else:
                        add("accuracy", photons_str(p), 0, a_m, b_m, a_s, b_s, method="seed means (no bootstrap)")
        for col in extra:
            for p in SEED_MEAN_LEVELS:
                a_m, a_s = _seed_level(df, dataset, pa, na, p, 0, col)
                b_m, b_s = _seed_level(df, dataset, pb, nb, p, 0, col)
                add(col, photons_str(p), 0, a_m, b_m, a_s, b_s,
                    method="seed means of per-run means (no per-image data, no CI)")
    if rows:
        p = np.array([r["p_boot"] for r in rows], dtype=np.float64)
        ph = holm(p)
        for r, v in zip(rows, ph):
            r["p_holm"] = v
            r["significant"] = "" if np.isnan(v) else ("yes" if v < ALPHA else "no")
    return rows


# --------------------------------------------------------------------------- main
def run_analysis(metrics_path: Path = RESULTS_DIR / "metrics_all.csv", out_dir: Path = RESULTS_DIR,
                 runs_dir: Path = RUNS_DIR, n_boot: int = N_BOOT, bootstrap: bool = True,
                 datasets: Sequence[str] | None = None, log=print) -> dict:
    t0 = time.time()
    df = load_metrics(metrics_path)
    present = [d for d in DATASETS if (df.dataset == d).any() and (datasets is None or d in datasets)]
    df = df[df.dataset.isin(present)].copy()
    runs = robustness_runs(df)
    boot_cis, stats_rows = {}, []
    for ds in present:
        if bootstrap:
            t = time.time()
            keys, full, boot = bootstrap_dataset(ds, df, test_labels(ds), n_boot=n_boot, runs_dir=runs_dir)
            for k, v in group_cis(keys, full, boot).items():
                boot_cis[(ds, *k)] = v
            stats_rows += comparison_rows(ds, df, runs, keys, full, boot)
            log(f"  {ds}: bootstrap of {len(keys)} curves x {n_boot} resamples in {time.time() - t:.1f} s")
            del boot
        else:
            stats_rows += comparison_rows(ds, df, runs)
    summary = summarize(df, runs, boot_cis)
    stats = pd.DataFrame(stats_rows, columns=STATS_COLUMNS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_dir / "robustness_runs.csv", index=False, float_format="%.6g")
    summary.to_csv(out_dir / "summary_robustness.csv", index=False, float_format="%.6g")
    stats.to_csv(out_dir / "stats_comparisons.csv", index=False, float_format="%.6g")
    log(f"wrote robustness_runs.csv ({len(runs)} rows), summary_robustness.csv ({len(summary)} rows), "
        f"stats_comparisons.csv ({len(stats)} rows) to {out_dir} in {time.time() - t0:.1f} s")
    return {"runs": runs, "summary": summary, "stats": stats}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Robustness score, AUC and paired bootstrap statistics")
    ap.add_argument("--metrics", default=str(RESULTS_DIR / "metrics_all.csv"))
    ap.add_argument("--out", default=str(RESULTS_DIR))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--no-bootstrap", action="store_true", help="skip the bootstrap (no dataset download needed)")
    ap.add_argument("--datasets", nargs="*", default=None)
    a = ap.parse_args(argv)
    run_analysis(Path(a.metrics), Path(a.out), Path(a.runs_dir), a.n_boot, not a.no_bootstrap, a.datasets)
    return 0


if __name__ == "__main__":
    sys.exit(main())

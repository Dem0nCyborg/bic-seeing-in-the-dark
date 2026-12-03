"""Check the Phase 5 Exit Gate (plan §5, Phase 5) and draw the CIFAR quick-look plot.

Usage:  python scripts/check_phase5_gate.py [--runs-dir runs] [--no-data] [--no-plot]

* all 15 CIFAR runs of the compressed track (P1, P3, P4, P5, P6 x seeds 0, 1, 2): plan §3.5 files,
  training complete with no smoke-test limits, last.pt removed, model loads on CPU, eval.csv schema
  and row count, preds.npz keys / int8 [10000], (with the downloads) accuracy recomputed from preds.npz;
* every CIFAR run records a clean commit and the frozen retina values; if the runs record more than
  one commit, git must show no difference between them in the training and evaluation code
  (src/, configs/, requirements.txt, scripts/sweep.py, scripts/slurm/), and configs/retina.yaml at
  every recorded commit equals tag phase-03-complete;
* results/metrics_all.csv has 810 (Phase 4) + 15 x 15 + 6 x 15 (fixed exposure for P1, P5) = 1,125
  rows and equals the run eval.csv files;
* clean CIFAR accuracy P5 >= 50% and P1 >= 35% (every seed);
* no NaNs, accuracies in [0, 1], spikes per image > 0 for every CIFAR SNN row at clean.
Writes results/figures/quicklook_phase5.png (accuracy vs photons; a check, not a final figure),
prints a summary table for the handover and exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from collect_results import collect, core_pipelines, expected_rows  # noqa: E402
from src.evaluate import EVAL_COLUMNS, load_run, preds_key  # noqa: E402
from src.pipelines import eval_norm_modes, frontend_macs, get_pipeline  # noqa: E402
from src.utils import CONFIG_DIR, RESULTS_DIR, load_yaml, make_run_id  # noqa: E402
from sweep import run_list  # noqa: E402

DATASET = "cifar10g"
SEEDS = [0, 1, 2]
N_ROWS_GATE = 1125
CLEAN_MIN = {"P5": 0.50, "P1": 0.35}
RETINA_KEYS = ("sigma_c", "sigma_a", "eps_rel")
FROZEN_TAG = "phase-03-complete"
CODE_PATHS = ("src", "configs", "requirements.txt", "scripts/sweep.py", "scripts/slurm")


def _strip(commit: str) -> str:
    return str(commit).removesuffix("-nodirtycheck")


def _git(*args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    except OSError:
        return None


def quicklook(m: pd.DataFrame, pipelines: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = m[(m.dataset == DATASET) & (m.sigma_read == 0)].copy()
    m["p"] = m.photons.astype(float)
    xs = [1, 3, 10, 30, 100, 300, 1000]
    x_clean = 3000
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, pid in enumerate(pipelines):
        for mode in eval_norm_modes(pid):
            g = m[(m.pipeline == pid) & (m.norm_eval == mode)].groupby("p")["accuracy"].agg(["mean", "std"])
            lab = pid + ("-fixed" if mode == "fixed" else "")
            ax.plot(xs, [g.loc[x, "mean"] for x in xs], "--" if mode == "fixed" else "-",
                    color=f"C{i}", marker="o", ms=3, label=lab)
            ax.errorbar([x_clean], [g.loc[math.inf, "mean"]], yerr=[g.loc[math.inf, "std"]],
                        fmt="x" if mode == "fixed" else "s", color=f"C{i}", ms=4)
    ax.set_xscale("log")
    ax.set_xticks(xs + [x_clean], [str(x) for x in xs] + ["clean"])
    ax.set_xlabel("photons per pixel (sigma_read 0)")
    ax.set_ylabel("test accuracy")
    ax.set_title(f"{DATASET}: mean over seeds {SEEDS} (quick look)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--metrics", default=str(RESULTS_DIR / "metrics_all.csv"))
    ap.add_argument("--no-data", action="store_true", help="skip the checks that need the dataset downloads")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    runs_dir = Path(a.runs_dir)
    pipelines = core_pipelines(DATASET)
    fails: list[str] = []

    def check(ok: bool, msg: str, quiet: bool = False) -> None:
        if not ok or not quiet:
            print(("  PASS  " if ok else "  FAIL  ") + msg)
        if not ok:
            fails.append(msg)

    rc = load_yaml(CONFIG_DIR / "retina.yaml")
    check(rc.get("status") == "FROZEN", f"configs/retina.yaml status {rc.get('status')}")
    print(f"  INFO  track {load_yaml(CONFIG_DIR / 'base.yaml')['track']}: CIFAR pipelines {pipelines}")
    labels = None
    if not a.no_data:
        from src.data import get_dataset_numpy
        labels = get_dataset_numpy(DATASET, "test")[1]

    runs = run_list([DATASET], pipelines, SEEDS)
    print(f"\nRuns ({len(runs)} expected); one line per run, failures listed under it")
    train_commits, eval_commits, info = set(), set(), []
    for d, pid, s in runs:
        rid = make_run_id(d, pid, s)
        rd = runs_dir / rid
        n_fail = len(fails)
        files = all((rd / f).exists() for f in ("config.yaml", "model.pt", "train_log.csv", "eval.csv", "preds.npz"))
        check(files, f"{rid}: config.yaml, model.pt, train_log.csv, eval.csv, preds.npz exist", quiet=True)
        if not files:
            print(f"  ----  {rid}")
            continue
        check(not (rd / "last.pt").exists(), f"{rid}: last.pt removed", quiet=True)
        cfg = load_yaml(rd / "config.yaml")
        run, ev = cfg["run"], cfg.get("evaluation_run") or {}
        check(run.get("status") == "complete", f"{rid}: training complete", quiet=True)
        check(not run.get("debug") and not ev.get("limit"), f"{rid}: no smoke-test limits", quiet=True)
        check(cfg["training"]["max_epochs"] == 30 and cfg["encoding"]["T"] == 25,
              f"{rid}: max_epochs {cfg['training']['max_epochs']}, T {cfg['encoding']['T']}", quiet=True)
        tc, ec = str(run.get("git_commit", "unknown")), str(ev.get("git_commit", "unknown"))
        check(tc != "unknown" and not tc.endswith("-dirty") and ec != "unknown" and not ec.endswith("-dirty"),
              f"{rid}: clean commit recorded (train {tc[:12]}, eval {ec[:12]})", quiet=True)
        train_commits.add(_strip(tc))
        eval_commits.add(_strip(ec))
        r = cfg.get("retina") or {}
        check(r.get("status") == "FROZEN" and all(r.get(k) == rc.get(k) for k in RETINA_KEYS)
              and r.get("gains") == rc.get("gains"), f"{rid}: frozen retina values", quiet=True)
        load_run(rd, "cpu")

        df = pd.read_csv(rd / "eval.csv")
        modes = eval_norm_modes(pid)
        check(list(df.columns) == EVAL_COLUMNS, f"{rid}: eval.csv columns = plan §3.5", quiet=True)
        check(len(df) == 15 * len(modes) and sorted(set(df.norm_eval)) == sorted(modes)
              and not df.duplicated(["photons", "sigma_read", "norm_eval"]).any(),
              f"{rid}: {len(df)} rows, norm {sorted(set(df.norm_eval))}", quiet=True)
        check(int(df.seed.iloc[0]) == s and df.dataset.iloc[0] == d and df.pipeline.iloc[0] == pid,
              f"{rid}: identifiers in eval.csv", quiet=True)
        check((df.n_images == 10000).all(), f"{rid}: n_images 10000", quiet=True)
        fe = frontend_macs(pid, d, rc)
        check((df.frontend_macs_per_img == fe).all(), f"{rid}: frontend_macs_per_img = {fe}", quiet=True)
        preds = np.load(rd / "preds.npz")
        keys = {preds_key(float(x.photons), x.sigma_read, x.norm_eval) for x in df.itertuples()}
        check(set(preds.files) == keys and all(preds[k].dtype == np.int8 and preds[k].shape == (10000,)
                                               for k in preds.files),
              f"{rid}: preds.npz keys match eval.csv, int8 [10000]", quiet=True)
        if labels is not None:
            worst = max(abs((preds[preds_key(float(x.photons), x.sigma_read, x.norm_eval)] == labels).mean()
                            - x.accuracy) for x in df.itertuples())
            check(worst < 1e-9, f"{rid}: accuracy recomputed from preds.npz = eval.csv", quiet=True)
        print(("  PASS  " if len(fails) == n_fail else "  ^^^^  ") + f"{rid}")
        info.append({"pid": pid, "best_epoch": run.get("best_epoch"), "epochs": run.get("epochs_trained"),
                     "s_per_epoch": run.get("mean_epoch_time_s"), "device": run.get("device_name")})

    print("\nProvenance")
    commits = sorted(train_commits | eval_commits)
    print(f"  INFO  recorded commits: train {sorted(train_commits)}, eval {sorted(eval_commits)}")
    check(len(commits) >= 1, "commit recorded for every CIFAR run")
    if len(commits) > 1:
        # Runs may record more than one commit (e.g. the checkout advanced while jobs ran). That is
        # accepted only if no file that affects training or evaluation differs between those commits.
        base = commits[0]
        for c in commits[1:]:
            res = _git("diff", "--name-only", base, c, "--", *CODE_PATHS)
            if res is None or res.returncode != 0:
                check(False, f"git can compare {base[:12]} and {c[:12]} (run this check where git works)")
                continue
            changed = res.stdout.split()
            check(not changed, f"training/evaluation code identical at {base[:12]} and {c[:12]} "
                  f"({', '.join(CODE_PATHS)})" + (f"; changed: {changed}" if changed else ""))
    for c in commits:
        res = _git("diff", "--quiet", FROZEN_TAG, c, "--", "configs/retina.yaml")
        if res is None or res.returncode not in (0, 1):
            print(f"  ----  git cannot compare {c[:12]} with {FROZEN_TAG} here (skipped)")
        else:
            check(res.returncode == 0, f"configs/retina.yaml at {c[:12]} is identical to {FROZEN_TAG}")

    print("\nresults/metrics_all.csv")
    mpath = Path(a.metrics)
    check(mpath.exists(), f"{mpath} exists")
    if not mpath.exists():
        print("\nRESULT: FAIL"); return 1
    m_str = pd.read_csv(mpath, dtype=str, keep_default_na=False)
    check(list(m_str.columns) == EVAL_COLUMNS, "columns = plan §3.5")
    n_exp = expected_rows(["mnist", "fmnist", DATASET])
    check(len(m_str) == N_ROWS_GATE == n_exp, f"{len(m_str)} rows (gate {N_ROWS_GATE}; "
          f"{(m_str.dataset == DATASET).sum()} CIFAR)")
    fresh = collect(runs_dir)
    check(fresh.equals(m_str), "identical to the concatenated run eval.csv files (rerun collect_results.py if not)")
    m = pd.read_csv(mpath)
    c = m[m.dataset == DATASET]
    if c.empty:
        print("\nRESULT: FAIL (no CIFAR rows yet: are the jobs finished? then rerun collect_results.py)")
        return 1
    num = ["accuracy", "n_images", "frontend_macs_per_img", "energy_body_pJ", "energy_frontend_pJ", "energy_total_pJ"]
    check(not m[num].isna().any().any(), "no NaNs in accuracy, n_images and energy columns")
    snn = c.model == "snn"
    snn_cols = ["input_spikes_per_img", "spikes_L1", "spikes_L2", "spikes_L3", "spikes_out",
                "spikes_per_img", "synops_per_img"]
    check(not c.loc[snn, snn_cols].isna().any().any(), "no NaNs in CIFAR SNN spike / SynOps columns (L1-L3)")
    check(m.accuracy.between(0, 1).all(), "all accuracies within [0, 1]")
    clean = np.isinf(c.photons.astype(float))
    sp = c.loc[snn & clean, "spikes_per_img"]
    check(len(sp) > 0 and (sp > 0).all(),
          f"spikes per image > 0 for all {len(sp)} CIFAR SNN rows at clean (min {sp.min():.0f})")

    print("\nAccuracy thresholds (clean CIFAR test, native normalization)")
    native = c[[n == get_pipeline(p)["norm"] for n, p in zip(c.norm_eval, c.pipeline)]]
    nc = native[np.isinf(native.photons.astype(float))]
    for pid, thr in CLEAN_MIN.items():
        acc = nc[nc.pipeline == pid].sort_values("seed").accuracy.tolist()
        check(len(acc) == 3 and min(acc) >= thr, f"{pid} clean {[round(x, 4) for x in acc]} >= {thr}")
    stds = nc.groupby("pipeline").accuracy.std(ddof=1)
    print("  INFO  clean std across seeds (pts): "
          + ", ".join(f"{p} {100 * v:.2f}" for p, v in stds.items()))

    rows = []
    for pid in pipelines:
        sub = native[native.pipeline == pid]
        r0 = sub[sub.sigma_read == 0].assign(p=lambda x: x.photons.astype(float))

        def acc(p, df=r0):
            return df[df.p == p].accuracy
        r1 = sub[(sub.sigma_read == 1) & (sub.photons.astype(float) == 1)].accuracy
        cl = r0[np.isinf(r0.p)]
        rows.append({"pipeline": pid,
                     "clean": f"{100 * acc(math.inf).mean():.2f}±{100 * acc(math.inf).std():.2f}",
                     **{f"{p}ph": f"{100 * acc(p).mean():.2f}" for p in (1000, 100, 10, 3, 1)},
                     "1ph_r1": f"{100 * r1.mean():.2f}",
                     "spikes": f"{cl.spikes_per_img.mean():.0f}" if get_pipeline(pid)["model"] == "snn" else "-",
                     "E_uJ": f"{cl.energy_total_pJ.mean() / 1e6:.2f}"})
    print("\nSummary (CIFAR test accuracy %, mean over seeds; clean mean±std; spikes and energy at clean)")
    print(pd.DataFrame(rows).to_string(index=False))
    fx = c[(c.norm_eval == "fixed") & (c.sigma_read == 0)].assign(p=lambda x: x.photons.astype(float))
    if len(fx):
        t = fx.groupby(["pipeline", "p"]).accuracy.mean().unstack("p")[[1000, 100, 10, 1]] * 100
        print("\nFixed exposure (mean accuracy %)\n" + t.round(2).to_string())
    if info:
        ti = pd.DataFrame(info)
        print("\nTraining (mean over seeds): epochs trained, best epoch, s/epoch")
        print(ti.groupby("pid")[["epochs", "best_epoch", "s_per_epoch"]].mean().round(1).to_string())
        print("devices:", ", ".join(f"{k} x{v}" for k, v in ti.device.value_counts().items()))

    if not a.no_plot:
        out = RESULTS_DIR / "figures" / "quicklook_phase5.png"
        quicklook(m, pipelines, out)
        print(f"\nquick-look plot: {out.relative_to(REPO_ROOT)}")
    print("\nRESULT:", "PASS" if not fails else f"FAIL ({len(fails)} checks)")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Phase 7 Exit Gate checker (plan §5, Phase 7).

    python scripts/check_phase7_gate.py [--no-data] [--timed]

Checks
  1. Every Phase 7 output exists (statistics CSVs, Figs 1-6 and appendix as PNG + PDF where planned, Fig 4 tables
     as CSV, Markdown and LaTeX, report/findings.md); the frozen configs are still FROZEN.
  2. The summary and comparison tables are complete (every pipeline, norm mode and sigma_read; the whole comparison
     family per dataset, P7 - P1 only where P7 exists) and internally consistent (Holm recomputes, CI contains the
     estimate).
  3. Three table numbers recomputed by hand from results/metrics_all.csv with independent code (csv module and
     plain arithmetic, no src.analysis) and compared with the Fig 4 table: F-MNIST P4 AUC_abs, CIFAR P1 accuracy at
     1 photon, MNIST P1-fixed robustness score; plus the RQ3 energy figure quoted in findings.md.
  4. report/findings.md answers RQ1-RQ4, each with numbers.
  5. (data) Per-image predictions in runs/*/preds.npz reproduce every seed-mean accuracy in metrics_all.csv.
  6. (--timed) scripts/make_all_figures.py runs on CPU in under 5 minutes.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
RES, FIG = REPO / "results", REPO / "results" / "figures"
RESULTS: list[tuple[bool, str]] = []


def check(ok: bool, msg: str) -> None:
    RESULTS.append((bool(ok), msg))
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}")


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def outputs() -> None:
    files = [RES / f for f in ("robustness_runs.csv", "summary_robustness.csv", "stats_comparisons.csv",
                               "metrics_all.csv", "xai_precision.csv", "deletion.csv")]
    files += [FIG / f"{s}.{e}" for s in ("fig3_accuracy_vs_light", "fig5_efficiency", "figA1_read_noise",
                                          "figA2_fixed_vs_global") for e in ("png", "pdf")]
    files += [FIG / f"{s}.{e}" for s in ("fig4_robustness_table", "fig4_comparisons") for e in ("csv", "md", "tex")]
    files += [FIG / f for f in ("fig1_lowlight_examples.png", "fig1_supp_fixed_vs_global.png",
                                "fig2_retina_frontend.png", "fig6_xai_mnist.png", "fig6_xai_fmnist.png",
                                "fig6_xai_cifar10g.png")]
    files += [REPO / "report" / "findings.md", REPO / "scripts" / "make_all_figures.py"]
    missing = [str(p.relative_to(REPO)) for p in files if not p.exists() or p.stat().st_size == 0]
    check(not missing, f"all {len(files)} Phase 7 outputs present" + (f"; missing: {missing}" if missing else ""))
    import yaml

    st = {n: yaml.safe_load((REPO / "configs" / n).read_text()).get("status") for n in ("retina.yaml", "xai_images.yaml")}
    check(all(v == "FROZEN" for v in st.values()), f"frozen configs still FROZEN: {st}")


def tables() -> None:
    from src.analysis import COMPARISONS, holm
    from src.pipelines import eval_norm_modes

    metrics = read_rows(RES / "metrics_all.csv")
    present = {}
    for r in metrics:
        present.setdefault(r["dataset"], set()).add(r["pipeline"])
    exp = sum(len(eval_norm_modes(p)) * 2 for ps in present.values() for p in ps)
    summ = read_rows(RES / "summary_robustness.csv")
    nan_ci = [r for r in summ if r["auc_abs_ci_lo"] in ("", "nan")]
    check(len(summ) == exp and not nan_ci,
          f"summary_robustness.csv: {len(summ)}/{exp} rows (pipeline x norm x sigma_read), all with bootstrap CIs")
    stats = read_rows(RES / "stats_comparisons.csv")
    ok, notes = True, []
    for ds, ps in present.items():
        want = {c[1] for c in COMPARISONS if c[2][0] in ps and c[3][0] in ps}
        got = {r["comparison"] for r in stats if r["dataset"] == ds}
        ok &= want == got
        rows = [r for r in stats if r["dataset"] == ds]
        p = [float(r["p_boot"]) if r["p_boot"] not in ("", "nan") else math.nan for r in rows]
        ph = holm(p)
        for r, h in zip(rows, ph):
            if not math.isnan(h) and abs(h - float(r["p_holm"])) > 1e-4:
                ok = False
            if r["ci_lo"] not in ("", "nan") and not (float(r["ci_lo"]) - 1e-9 <= float(r["diff"]) <= float(r["ci_hi"]) + 1e-9):
                ok = False
        notes.append(f"{ds} {len(got)} comparisons / {len(rows)} rows")
    check(ok, "stats_comparisons.csv: full family per dataset, Holm recomputes, CIs contain the estimates ("
          + "; ".join(notes) + ")")


def by_hand() -> None:
    m = read_rows(RES / "metrics_all.csv")

    def acc(ds, pid, norm, photons, r=0):
        return [float(x["accuracy"]) for x in m if x["dataset"] == ds and x["pipeline"] == pid
                and x["norm_eval"] == norm and x["photons"] == photons and int(x["sigma_read"]) == r]

    dim = ["1000", "300", "100", "30", "10", "3", "1"]
    table = (FIG / "fig4_robustness_table.md").read_text(encoding="utf-8").split("## sigma_read = 1")[0]

    def cell(ds_title, label, col):
        lines = [ln for ln in table.splitlines() if ln.startswith(f"| {ds_title} | {label} |")]
        header = [h.strip() for h in table.splitlines()[[i for i, ln in enumerate(table.splitlines())
                                                         if ln.startswith("| Dataset")][0]].strip("|").split("|")]
        return lines[0].strip("|").split("|")[header.index(col)].strip() if lines else ""

    # (a) Fashion-MNIST P4 AUC_abs: trapezoid over log10(photons) per seed, / 3, then mean and sample std
    aucs = []
    for s in (0, 1, 2):
        rid = f"fmnist_P4_s{s}"
        y = [float(next(x["accuracy"] for x in m if x["run_id"] == rid and x["photons"] == p
                        and x["sigma_read"] == "0" and x["norm_eval"] == "local")) for p in dim]
        xs = [math.log10(float(p)) for p in dim]
        aucs.append(sum((xs[i] - xs[i + 1]) * (y[i] + y[i + 1]) / 2 for i in range(6)) / 3)
    mine = f"{100 * statistics.mean(aucs):.2f} ± {100 * statistics.stdev(aucs):.2f}"
    got = cell("Fashion-MNIST", "P4", "AUC_abs (%)")
    check(mine == got, f"by hand: F-MNIST P4 AUC_abs {mine} (seeds {[round(100 * a, 2) for a in aucs]}) vs table {got}")

    # (b) CIFAR P1 accuracy at 1 photon
    v = acc("cifar10g", "P1", "global", "1")
    mine = f"{100 * statistics.mean(v):.2f} ± {100 * statistics.stdev(v):.2f}"
    got = cell("CIFAR-10 (grayscale)", "P1", "Acc 1 ph (%)")
    check(len(v) == 3 and mine == got, f"by hand: CIFAR P1 accuracy at 1 ph {mine} (seeds {v}) vs table {got}")

    # (c) MNIST P1-fixed robustness score: first level below 0.9 x clean, interpolated in log10(photons)
    scores = []
    for s in (0, 1, 2):
        rid = f"mnist_P1_s{s}"
        get = lambda p: float(next(x["accuracy"] for x in m if x["run_id"] == rid and x["photons"] == p  # noqa: E731
                                   and x["sigma_read"] == "0" and x["norm_eval"] == "fixed"))
        thr = 0.9 * get("inf")
        prev, sc = None, 1.0
        for p in dim:
            a = get(p)
            if a < thr:
                if prev is None:
                    sc = 1000.0
                else:
                    pp, pa = prev
                    t = (pa - thr) / (pa - a)
                    sc = 10 ** (math.log10(float(pp)) + t * (math.log10(float(p)) - math.log10(float(pp))))
                break
            prev = (p, a)
        scores.append(sc)
    mine = f"{statistics.mean(scores):.0f} ± {statistics.stdev(scores):.0f}"
    got = cell("MNIST", "P1-fixed", "Robustness score (ph)")
    check(mine == got, f"by hand: MNIST P1-fixed robustness score {mine} ph (seeds {[round(x, 1) for x in scores]}) vs table {got}")

    # (d) RQ3 energy quoted in findings.md: MNIST P4 total energy at clean (µJ)
    e = [float(x["energy_total_pJ"]) for x in m if x["dataset"] == "mnist" and x["pipeline"] == "P4"
         and x["photons"] == "inf" and x["norm_eval"] == "local"]
    mine = f"{statistics.mean(e) / 1e6:.2f}"
    text = (REPO / "report" / "findings.md").read_text(encoding="utf-8")
    check(f"| MNIST |" in text and f"{mine} vs 8.00" in text,
          f"by hand: MNIST P4 estimated energy at clean {mine} µJ quoted in findings.md (RQ3 table)")


def findings() -> None:
    text = (REPO / "report" / "findings.md").read_text(encoding="utf-8")
    parts = re.split(r"\n## ", text)
    ok, notes = True, []
    for rq in ("RQ1", "RQ2", "RQ3", "RQ4"):
        sec = next((p for p in parts if p.startswith(rq + ":")), "")
        n = len(re.findall(r"[−-]?\d+\.\d+", sec))
        has = "**Answer" in sec
        ok &= has and n >= 10
        notes.append(f"{rq}: answer {'yes' if has else 'no'}, {n} numbers")
    check(ok, "findings.md: " + "; ".join(notes))


def preds_match() -> None:
    import numpy as np

    from src import analysis as an

    df = an.load_metrics()
    worst = 0.0
    n = 0
    for ds in [d for d in ("mnist", "fmnist", "cifar10g") if (df.dataset == d).any()]:
        labels = an.test_labels(ds)
        curves = an.correctness_curves(ds, an.groups_for(df, ds), labels)
        for (pid, norm, r), c in curves.items():
            for j, p in enumerate(an.LEVELS):
                rr = 0 if math.isinf(p) else r
                v = df[(df.dataset == ds) & (df.pipeline == pid) & (df.norm_eval == norm) & (df.photons_f == p)
                       & (df.sigma_read == rr)].accuracy.mean()
                worst = max(worst, abs(float(c[:, j].mean()) - float(v)))
                n += 1
    check(worst < 1e-9, f"preds.npz reproduces all {n} seed-mean accuracies of metrics_all.csv (max diff {worst:.1e})")
    del np


def timed() -> None:
    t = time.time()
    proc = subprocess.run([sys.executable, "scripts/make_all_figures.py"], cwd=REPO, capture_output=True, text=True)
    dt = time.time() - t
    check(proc.returncode == 0 and dt < 300, f"make_all_figures.py: exit {proc.returncode}, {dt:.1f} s (< 300 s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-data", action="store_true", help="skip the check that needs the test labels")
    ap.add_argument("--timed", action="store_true", help="also run make_all_figures.py and time it")
    a = ap.parse_args(argv)
    if a.timed:
        timed()
    outputs()
    tables()
    by_hand()
    findings()
    if not a.no_data:
        preds_match()
    n_ok = sum(ok for ok, _ in RESULTS)
    print(f"\nRESULT: {'PASS' if n_ok == len(RESULTS) else 'FAIL'} ({n_ok}/{len(RESULTS)} checks)")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())

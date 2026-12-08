"""Final result figures and tables (plan Phase 7): Figs 3-5, the Fig 4 tables and the appendix figures.

    python scripts/fig_results.py

Reads only committed CSVs: results/metrics_all.csv, results/summary_robustness.csv and
results/stats_comparisons.csv (from ``python -m src.analysis``). CPU only, no dataset needed.

Writes to results/figures/
  fig3_accuracy_vs_light.{png,pdf}    accuracy vs photons, one panel per dataset, one line per pipeline
                                      (native normalization, sigma_read 0), mean +- std over seeds,
                                      log x-axis, clean as a separate point
  fig4_robustness_table.{csv,md,tex}  robustness score and AUC per pipeline with seed std and 95 % CIs
  fig4_comparisons.{csv,md,tex}       the comparison family: differences with 95 % CIs and Holm p
  fig5_efficiency.{png,pdf}           spikes and estimated energy at clean and 10 photons (front end
                                      stacked separately) and accuracy vs energy (log energy)
  figA1_read_noise.{png,pdf}          as Fig 3 with sigma_read = 1
  figA2_fixed_vs_global.{png,pdf}     P1 and P5 with fixed exposure vs global normalization
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
DATASETS = ("mnist", "fmnist", "cifar10g")
TITLES = {"mnist": "MNIST", "fmnist": "Fashion-MNIST", "cifar10g": "CIFAR-10 (grayscale)"}
NATIVE = {"P1": "global", "P2": "global", "P3": "global", "P4": "local", "P5": "global", "P6": "local",
          "P7": "local"}
NAMES = {"P1": "P1 SNN rate", "P2": "P2 SNN latency", "P3": "P3 SNN DoG", "P4": "P4 SNN retina",
         "P5": "P5 CNN", "P6": "P6 CNN retina", "P7": "P7 SNN adapt"}
# Fixed categorical order (one colour per pipeline in every figure), plus a marker per pipeline as
# secondary encoding; CNN lines are dashed.
COLORS = {"P1": "#257de0", "P2": "#f47230", "P3": "#00b894", "P4": "#f2a600", "P5": "#ee7fac",
          "P6": "#008a17", "P7": "#6a4ce2"}
MARKERS = {"P1": "o", "P2": "v", "P3": "s", "P4": "D", "P5": "^", "P6": "P", "P7": "X"}
DIM = (1000, 300, 100, 30, 10, 3, 1)
CLEAN_X = 3000.0
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 200,
    "pdf.fonttype": 42,
})


def is_cnn(pid: str) -> bool:
    return pid in ("P5", "P6")


def pipelines_of(df: pd.DataFrame, ds: str) -> list[str]:
    return sorted(set(df.loc[df.dataset == ds, "pipeline"]), key=lambda p: int(p[1:]))


def save(fig, out: Path, stem: str) -> list[Path]:
    paths = [out / f"{stem}.png", out / f"{stem}.pdf"]
    for p in paths:
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return paths


def curve(df: pd.DataFrame, ds: str, pid: str, norm: str, r: int, col: str = "accuracy"):
    """(mean [8], std [8]) over seeds for clean + 1000 ... 1; clean is always the sigma_read 0 row."""
    sub = df[(df.dataset == ds) & (df.pipeline == pid) & (df.norm_eval == norm)]
    m, s = [], []
    for p in (math.inf,) + DIM:
        rr = 0 if math.isinf(p) else r
        v = sub[(sub.photons_f == p) & (sub.sigma_read == rr)][col].astype(float)
        m.append(v.mean())
        s.append(v.std(ddof=1))
    return np.asarray(m), np.asarray(s)


def accuracy_axes(ax, ds: str, show_ylabel: bool, ymin: float = 0.0) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.75, CLEAN_X * 1.6)
    ax.set_xticks(list(DIM[::-1]) + [CLEAN_X])
    ax.set_xticklabels([str(p) for p in DIM[::-1]] + ["clean"])
    ax.minorticks_off()
    ax.axvline(math.sqrt(1000 * CLEAN_X), color=INK2, lw=0.8, ls=":")
    if ymin <= 10:
        ax.axhline(10, color=INK2, lw=0.8, ls=(0, (1, 3)))
    ax.set_ylim(ymin, 101)
    ax.set_title(TITLES[ds], color=INK)
    ax.set_xlabel("photons per pixel (white pixel)")
    if show_ylabel:
        ax.set_ylabel("test accuracy (%)")


def plot_curves(ax, df, ds, items, r) -> float:
    """items: list of (pipeline, norm, linestyle, label). Returns a y-axis floor (multiple of 10)."""
    lowest = 100.0
    x = np.asarray(DIM, dtype=float)
    for pid, norm, ls, _ in items:
        m, s = curve(df, ds, pid, norm, r)
        m, s = 100 * m, 100 * np.nan_to_num(s)
        c = COLORS[pid]
        ax.fill_between(x, m[1:] - s[1:], m[1:] + s[1:], color=c, alpha=0.15, lw=0)
        ax.plot(x, m[1:], color=c, ls=ls, marker=MARKERS[pid], ms=4.2, mec="white", mew=0.6)
        ax.errorbar([CLEAN_X], [m[0]], yerr=[s[0]], color=c, marker=MARKERS[pid], ms=4.2, mec="white",
                    mew=0.6, capsize=0, lw=1.0)
        lowest = min(lowest, float(np.min(m - s)))
    return max(0.0, 10.0 * math.floor((lowest - 2) / 10))


def fig_accuracy(df: pd.DataFrame, out: Path, r: int, stem: str, title: str) -> list[Path]:
    present = [d for d in DATASETS if (df.dataset == d).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 3.3), squeeze=False)
    handles = {}
    for k, ds in enumerate(present):
        ax = axes[0, k]
        items = [(p, NATIVE[p], "--" if is_cnn(p) else "-", NAMES[p]) for p in pipelines_of(df, ds)]
        accuracy_axes(ax, ds, k == 0, plot_curves(ax, df, ds, items, r))
        for p, _, ls, lab in items:
            handles[p] = Line2D([], [], color=COLORS[p], ls=ls, marker=MARKERS[p], ms=4.5, mec="white", label=lab)
    order = sorted(handles, key=lambda p: int(p[1:]))
    fig.legend([handles[p] for p in order], [handles[p].get_label() for p in order], loc="lower center",
               ncol=len(order), frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(title, fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return save(fig, out, stem)


def fig_fixed(df: pd.DataFrame, out: Path) -> list[Path]:
    present = [d for d in DATASETS if (df.dataset == d).any()]
    fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 3.3), squeeze=False)
    for k, ds in enumerate(present):
        ax = axes[0, k]
        items = [("P1", "global", "-", ""), ("P1", "fixed", ":", ""), ("P5", "global", "-", ""),
                 ("P5", "fixed", ":", "")]
        accuracy_axes(ax, ds, k == 0, plot_curves(ax, df, ds, items, 0))
    hs = [Line2D([], [], color=COLORS["P1"], marker=MARKERS["P1"], ls="-", label="P1 SNN, global (auto-exposure)"),
          Line2D([], [], color=COLORS["P1"], marker=MARKERS["P1"], ls=":", label="P1 SNN, fixed exposure"),
          Line2D([], [], color=COLORS["P5"], marker=MARKERS["P5"], ls="-", label="P5 CNN, global (auto-exposure)"),
          Line2D([], [], color=COLORS["P5"], marker=MARKERS["P5"], ls=":", label="P5 CNN, fixed exposure")]
    fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Fig A2 - Fixed exposure vs global normalization (same trained models, sigma_read = 0), "
                 "mean +- std over 3 seeds", fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return save(fig, out, "figA2_fixed_vs_global")


def level_means(df, ds, pid, p, col):
    v = df[(df.dataset == ds) & (df.pipeline == pid) & (df.norm_eval == NATIVE[pid]) & (df.photons_f == p)
           & (df.sigma_read == 0)][col].astype(float)
    return float(v.mean()), float(v.std(ddof=1))


def fig_efficiency(df: pd.DataFrame, out: Path) -> list[Path]:
    present = [d for d in DATASETS if (df.dataset == d).any()]
    fig, axes = plt.subplots(len(present), 3, figsize=(10.5, 2.75 * len(present)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.0, 1.15, 1.0]})
    levels = ((math.inf, "clean", 1.0), (10, "10 ph", 0.45))
    w = 0.38
    for i, ds in enumerate(present):
        pids = pipelines_of(df, ds)
        snn = [p for p in pids if not is_cnn(p)]
        ax = axes[i, 0]
        for j, p in enumerate(snn):
            for k, (lev, _, alpha) in enumerate(levels):
                x = j + (k - 0.5) * w
                inp, _ = level_means(df, ds, p, lev, "input_spikes_per_img")
                net, net_sd = level_means(df, ds, p, lev, "spikes_per_img")
                ax.bar(x, inp / 1e3, w * 0.92, color=COLORS[p], alpha=alpha * 0.45, lw=0)
                ax.bar(x, net / 1e3, w * 0.92, bottom=inp / 1e3, color=COLORS[p], alpha=alpha, lw=0)
        ax.set_xticks(range(len(snn)))
        ax.set_xticklabels(snn)
        ax.set_ylabel(f"{TITLES[ds]}\nspikes per image (x1000)")
        ax.grid(axis="x", visible=False)
        if i == 0:
            ax.set_title("Spikes per image (SNNs)")
        ax = axes[i, 1]
        for j, p in enumerate(pids):
            for k, (lev, _, alpha) in enumerate(levels):
                x = j + (k - 0.5) * w
                body, _ = level_means(df, ds, p, lev, "energy_body_pJ")
                fe, _ = level_means(df, ds, p, lev, "energy_frontend_pJ")
                ax.bar(x, fe / 1e6, w * 0.92, color="#9c9c9c", alpha=alpha, lw=0)
                ax.bar(x, body / 1e6, w * 0.92, bottom=fe / 1e6, color=COLORS[p], alpha=alpha, lw=0,
                       hatch="//" if is_cnn(p) else None, edgecolor="white")
        ax.set_xticks(range(len(pids)))
        ax.set_xticklabels(pids)
        ax.set_ylabel("estimated energy per image (µJ)")
        ax.grid(axis="x", visible=False)
        if i == 0:
            ax.set_title("Estimated energy (body on top of front end)")
        ax = axes[i, 2]
        for p in pids:
            for lev, _, alpha in levels:
                acc, _ = level_means(df, ds, p, lev, "accuracy")
                e, _ = level_means(df, ds, p, lev, "energy_total_pJ")
                ax.scatter(e / 1e6, 100 * acc, s=34, marker=MARKERS[p], color=COLORS[p] if lev == math.inf else "white",
                           edgecolors=COLORS[p], linewidths=1.3, zorder=3)
            a0, _ = level_means(df, ds, p, math.inf, "accuracy")
            a1, _ = level_means(df, ds, p, 10, "accuracy")
            e0, _ = level_means(df, ds, p, math.inf, "energy_total_pJ")
            e1, _ = level_means(df, ds, p, 10, "energy_total_pJ")
            ax.plot([e0 / 1e6, e1 / 1e6], [100 * a0, 100 * a1], color=COLORS[p], lw=0.8, alpha=0.6, zorder=2)
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        ticks = [t for t in MaxNLocator(5).tick_values(lo, hi) if lo <= t <= hi]
        ax.minorticks_off()
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel("estimated energy per image (µJ, log)")
        ax.set_ylabel("test accuracy (%)")
        if i == 0:
            ax.set_title("Accuracy vs estimated energy")
    hs = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], ls="", ms=6, label=NAMES[p]) for p in NAMES]
    hs += [Patch(color=INK2, alpha=1.0, label="clean (solid bar / filled marker)"),
           Patch(color=INK2, alpha=0.45, label="10 photons (light bar / open marker)"),
           Patch(color="#9c9c9c", label="front end (DoG / adaptation)"),
           Patch(facecolor="white", edgecolor=INK2, hatch="//", label="CNN body (MACs)")]
    fig.legend(handles=hs, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.045))
    fig.suptitle("Fig 5 - Spikes and estimated energy (Horowitz 2014, 45 nm: 0.9 pJ per SynOp, 4.6 pJ per MAC; "
                 "estimates, not hardware measurements). Mean over 3 seeds; spike bars: input spikes (light) "
                 "+ network spikes", fontsize=8.5, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return save(fig, out, "fig5_efficiency")


# --------------------------------------------------------------------------- tables
def pm(m, s, scale=1.0, nd=1) -> str:
    if pd.isna(m):
        return ""
    return f"{scale * m:.{nd}f} ± {scale * s:.{nd}f}" if not pd.isna(s) else f"{scale * m:.{nd}f}"


def ci(lo, hi, scale=1.0, nd=1) -> str:
    return "" if pd.isna(lo) else f"[{scale * lo:.{nd}f}, {scale * hi:.{nd}f}]"


def fmt_p(p) -> str:
    if pd.isna(p):
        return ""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def score_str(row) -> str:
    flags = row["score_flags"] if isinstance(row["score_flags"], str) else ""
    s = pm(row["score_mean"], row["score_std"], nd=1 if row["score_mean"] < 100 else 0)
    if flags.startswith("le_1x") and flags == f"le_1x{int(row['n_seeds'])}":
        s = "≤ 1"
    elif flags:
        s += f" ({flags.replace('le_1', '≤1').replace('below_at_1000', '>1000')})"
    return s


def robustness_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        label = r.pipeline + ("-fixed" if r.norm_eval == "fixed" else "")
        rows.append({
            "Dataset": TITLES[r.dataset], "Pipeline": label, "sigma_read": int(r.sigma_read),
            "Clean acc (%)": pm(r.clean_acc_mean, r.clean_acc_std, 100, 2),
            "Acc 10 ph (%)": pm(r.acc_10ph_mean, r.acc_10ph_std, 100, 2),
            "Acc 1 ph (%)": pm(r.acc_1ph_mean, r.acc_1ph_std, 100, 2),
            "Robustness score (ph)": score_str(r),
            "Score, pooled [95% CI]": "" if pd.isna(r.score_pooled) else
            f"{r.score_pooled:.{1 if r.score_pooled < 100 else 0}f} "
            + ci(r.score_pooled_ci_lo, r.score_pooled_ci_hi, nd=1 if r.score_pooled < 100 else 0),
            "AUC_abs (%)": pm(r.auc_abs_mean, r.auc_abs_std, 100, 2),
            "AUC_abs 95% CI": ci(r.auc_abs_ci_lo, r.auc_abs_ci_hi, 100, 2),
            "AUC_rel": pm(r.auc_rel_mean, r.auc_rel_std, 1, 3),
            "AUC_rel 95% CI": ci(r.auc_rel_ci_lo, r.auc_rel_ci_hi, 1, 3),
        })
    return pd.DataFrame(rows)


def comparisons_table(stats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, comp), g in stats.groupby(["dataset", "comparison"], sort=False):
        def pick(metric, photons, r):
            x = g[(g.metric == metric) & (g.photons.astype(str) == photons) & (g.sigma_read == r)]
            return None if x.empty else x.iloc[0]

        def dstr(x, scale=100, nd=2):
            if x is None:
                return ""
            return f"{scale * x['diff']:+.{nd}f} {ci(x.ci_lo, x.ci_hi, scale, nd)}".strip()

        auc0, auc1 = pick("auc_abs", "dim", 0), pick("auc_abs", "dim", 1)
        rows.append({
            "Dataset": TITLES[ds], "RQ": g.rq.iloc[0], "Comparison": comp,
            "ΔAUC_abs (pts) [95% CI]": dstr(auc0), "p (Holm)": fmt_p(auc0.p_holm if auc0 is not None else np.nan),
            "ΔAcc clean (pts)": dstr(pick("accuracy", "inf", 0)),
            "ΔAcc 10 ph (pts)": dstr(pick("accuracy", "10", 0)),
            "ΔAcc 1 ph (pts)": dstr(pick("accuracy", "1", 0)),
            "Δlog10 score": dstr(pick("log10_score", "dim", 0), 1, 3),
            "ΔAUC_abs, sigma_read 1 (pts)": dstr(auc1),
            "p (Holm), sigma_read 1": fmt_p(auc1.p_holm if auc1 is not None else np.nan),
        })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def tex_escape(s: str) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("%", r"\%"), ("_", r"\_"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return (s.replace("±", r"$\pm$").replace("≤", r"$\le$").replace("Δ", r"$\Delta$")
            .replace("[", "{[}").replace("]", "{]}"))


def to_latex(df: pd.DataFrame, caption: str) -> str:
    cols = list(df.columns)
    out = [r"\begin{table}[t]", r"\centering", r"\scriptsize", f"\\caption{{{tex_escape(caption)}}}",
           r"\begin{tabular}{" + "l" * len(cols) + "}", r"\hline",
           " & ".join(tex_escape(c) for c in cols) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        out.append(" & ".join(tex_escape(r[c]) for c in cols) + r" \\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def write_table(df: pd.DataFrame, out: Path, stem: str, title: str, note: str) -> list[Path]:
    paths = [out / f"{stem}.csv", out / f"{stem}.md", out / f"{stem}.tex"]
    df.to_csv(paths[0], index=False)
    md = f"# {title}\n\n{note}\n\n"
    if "sigma_read" in df.columns:
        for r, g in df.groupby("sigma_read"):
            md += f"## sigma_read = {r}\n\n" + to_markdown(g.drop(columns="sigma_read")) + "\n"
        tex = "".join(to_latex(g.drop(columns="sigma_read"), f"{title} (sigma_read = {r}). {note}")
                      for r, g in df.groupby("sigma_read"))
    else:
        md += to_markdown(df)
        tex = to_latex(df, f"{title}. {note}")
    paths[1].write_text(md, encoding="utf-8")
    paths[2].write_text(tex, encoding="utf-8")
    return paths


ROBUST_NOTE = ("Mean ± std over 3 training seeds (native normalization; -fixed = the same P1/P5 models with fixed "
               "exposure). Robustness score: first light level (photons) where accuracy falls below 0.9 x clean, "
               "interpolated in log10(photons); lower = more robust; ≤ 1 = never falls below. AUC_abs = mean "
               "accuracy over log10(photons) from 1000 to 1 (trapezoid); AUC_rel = AUC_abs / clean accuracy. "
               "95% CIs: percentile bootstrap over test images (10,000 resamples) of the seed-pooled curve.")
COMP_NOTE = ("A - B, seed-averaged per-image correctness; 95% paired percentile bootstrap CI over test images "
             "(10,000 resamples, seed 0); p = two-sided bootstrap p-value, Holm-adjusted over all bootstrap tests "
             "of the dataset (smallest attainable value 0.014-0.017, set by the 10,000 resamples and the number of tests). Δlog10 score < 0 = A holds accuracy to a lower "
             "light level. Full rows (all levels, spikes and energy) in results/stats_comparisons.csv.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=str(RESULTS))
    a = ap.parse_args(argv)
    res = Path(a.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(res / "metrics_all.csv", dtype={"photons": str})
    df["photons_f"] = df["photons"].map(float)
    summary = pd.read_csv(res / "summary_robustness.csv")
    stats = pd.read_csv(res / "stats_comparisons.csv", dtype={"photons": str})
    written = []
    written += fig_accuracy(df, out, 0, "fig3_accuracy_vs_light",
                            "Fig 3 - Accuracy vs light level (trained on clean images, sigma_read = 0), "
                            "mean +- std over 3 seeds; y-axes start where the data do; dotted horizontal line = chance")
    written += write_table(robustness_table(summary), out, "fig4_robustness_table",
                           "Fig 4 - Robustness score and AUC", ROBUST_NOTE)
    written += write_table(comparisons_table(stats), out, "fig4_comparisons",
                           "Fig 4b - Pipeline comparisons (paired bootstrap)", COMP_NOTE)
    written += fig_efficiency(df, out)
    written += fig_accuracy(df, out, 1, "figA1_read_noise",
                            "Fig A1 - Accuracy vs light level with read noise (sigma_read = 1; clean point "
                            "without read noise), mean +- std over 3 seeds")
    written += fig_fixed(df, out)
    for p in written:
        print(f"wrote {p.relative_to(REPO) if p.is_relative_to(REPO) else p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

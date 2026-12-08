"""Live demo app (plan Phase 8): python -m demo.app

Runs the trained seed-0 models live on the CPU, offline. Three tabs:

1. Live comparison: pick (gallery, featured, draw, upload) an image, dim the light, and compare
   P1 (standard SNN), P4 (retina SNN), P5 (CNN) and optionally P6 (retina CNN) side by side:
   front-end input, prediction with top-3 probabilities, Grad-CAM, spikes and estimated energy;
   P4's retina maps and the output spike rasters of P1 and P4.
2. Light sweep: the chosen image at all 8 light levels for every shown pipeline.
3. Results: the final figures and key numbers from results/.

All model computation goes through src/inference.py. Energy numbers are estimates.
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import math
import os
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src import lowlight, retina  # noqa: E402
from src.inference import load_pipeline, run_pipeline, simulate_image  # noqa: E402
from src.utils import REPO_ROOT, RESULTS_DIR  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

ASSETS = Path(__file__).resolve().parent / "assets"
FIG_DIR = RESULTS_DIR / "figures"
DATASETS = ("mnist", "fmnist", "cifar10g")
DS_LABEL = {"mnist": "MNIST digits", "fmnist": "Fashion-MNIST", "cifar10g": "CIFAR-10 (grayscale)"}
DS_BY_LABEL = {v: k for k, v in DS_LABEL.items()}
CLASSES = {
    "mnist": [str(i) for i in range(10)],
    "fmnist": ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker",
               "Bag", "Ankle boot"],
    "cifar10g": ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"],
}
LEVELS = list(lowlight.PHOTONS)                      # [inf, 1000, 300, 100, 30, 10, 3, 1]
LEVEL_TEXT = ["Clean"] + [str(int(p)) for p in LEVELS[1:]]
PIPES = {
    "P1": {"name": "Standard SNN", "tags": ["auto-exposure", "rate-coded spikes"], "color": "#257de0"},
    "P4": {"name": "Retina SNN", "tags": ["local adaptation", "ON/OFF cells", "rate-coded spikes"],
           "color": "#f2a600"},
    "P5": {"name": "CNN", "tags": ["auto-exposure", "no spikes"], "color": "#ee7fac"},
    "P6": {"name": "Retina CNN", "tags": ["local adaptation", "ON/OFF cells", "no spikes"], "color": "#008a17"},
}
KIND_TEXT = {
    "retina_wins": "Retina SNN right, standard SNN wrong",
    "cnn_collapse": "Both SNNs right, CNN wrong",
    "standard_wins": "Standard SNN right, retina SNN wrong",
    "all_fail": "Every model wrong",
}
CAM_RGB = np.array([0, 183, 255], dtype=np.float32)   # single-hue attention overlay
ENERGY_NOTE = ("Energy figures are estimates from 45 nm per-operation costs (0.9 pJ per synaptic "
               "operation, 4.6 pJ per multiply-accumulate; Horowitz 2014), not hardware measurements.")


# --------------------------------------------------------------------------- data
@lru_cache(maxsize=None)
def pipeline(ds: str, pid: str):
    return load_pipeline(ds, pid, seed=0)


@lru_cache(maxsize=1)
def samples() -> dict:
    z = np.load(ASSETS / "samples.npz")
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=1)
def featured() -> dict:
    with open(ASSETS / "featured.json") as fh:
        return json.load(fh)


def sample_image(ds: str, i: int) -> np.ndarray:
    return samples()[f"{ds}_images"][i]


def sample_label(ds: str, i: int) -> int:
    return int(samples()[f"{ds}_labels"][i])


def stored_counts(ds: str, i: int, level: int, sigma_read: int) -> torch.Tensor:
    photons = LEVELS[level]
    if math.isinf(photons):
        return lowlight.clean_counts(sample_image(ds, i))
    key = f"{ds}_counts_p{LEVEL_TEXT[level]}_r{sigma_read}"
    return torch.from_numpy(samples()[key][i].astype(np.float32))


def default_state(ds: str = "mnist") -> dict:
    feats = featured()[ds]
    i = feats[0]["sample"] if feats else 0
    return {"ds": ds, "source": "gallery", "sample": int(i), "image": None}


def current_image(state: dict) -> tuple[np.ndarray, int | None]:
    if state["source"] == "gallery":
        return sample_image(state["ds"], state["sample"]), sample_label(state["ds"], state["sample"])
    return np.asarray(state["image"], dtype=np.float32), None


def counts_for(state: dict, level: int, sigma_read: int, resample: int) -> torch.Tensor:
    """The noisy image every pipeline sees: the evaluation's own noisy test image for gallery
    images (until "Resample noise"), otherwise freshly simulated photon noise."""
    image, _ = current_image(state)
    if state["source"] == "gallery" and resample == 0:
        return stored_counts(state["ds"], state["sample"], level, sigma_read)
    return simulate_image(image, state["ds"], LEVELS[level], sigma_read, None if resample == 0 else resample)


# --------------------------------------------------------------------------- image helpers
def _b64(arr: np.ndarray) -> str:
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def frontend_view(fe: torch.Tensor) -> np.ndarray:
    """1 channel: the image itself; 2 channels: ON lighter, OFF darker around mid-gray."""
    a = fe.numpy()
    if a.shape[0] == 1:
        return a[0]
    return np.clip(0.5 + 0.5 * (a[0] - a[1]), 0, 1)


def cam_overlay(base: np.ndarray, cam: torch.Tensor | None) -> tuple[np.ndarray, bool]:
    rgb = np.repeat(np.clip(base, 0, 1)[..., None], 3, axis=2).astype(np.float32) * 0.85
    if cam is None or float(cam.max()) <= 0:
        return (rgb * 255).astype(np.uint8), False
    c = (cam / cam.max()).numpy().astype(np.float32) ** 0.8
    a = (0.85 * c)[..., None]
    out = rgb * (1 - a) + (CAM_RGB / 255.0) * a
    return (np.clip(out, 0, 1) * 255).astype(np.uint8), True


def tile(arr: np.ndarray, caption: str, alt: str, cls: str = "") -> str:
    return (f'<figure class="tile {cls}"><img class="px" src="{_b64(arr)}" alt="{html.escape(alt)}">'
            f'<figcaption>{caption}</figcaption></figure>')


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


def fmt_energy(pj: float) -> str:
    return f"{pj / 1e6:.1f} µJ" if pj >= 1e6 else f"{pj / 1e3:.0f} nJ"


def photons_text(level: int) -> str:
    if level == 0:
        return "Clean"
    p = int(LEVELS[level])
    return f"{p:,} photon" + ("" if p == 1 else "s")


# --------------------------------------------------------------------------- live comparison
def model_card(ds: str, pid: str, r: dict, label: int | None) -> str:
    info, pipe = PIPES[pid], pipeline(ds, pid)
    names = CLASSES[ds]
    base = frontend_view(r["frontend"])
    over, has_cam = cam_overlay(base, r["cam"])
    probs = r["probs"].numpy()
    top = np.argsort(-probs, kind="stable")[:3]
    pred = r["pred"]
    if label is None:
        verdict = '<span class="pill neutral">No label</span>'
    elif pred == label:
        verdict = '<span class="pill ok">Correct</span>'
    else:
        verdict = '<span class="pill bad">Wrong</span>'
    bars = "".join(
        f'<li{" class=is-pred" if int(c) == pred else ""}><span class="cls">{html.escape(names[c])}</span>'
        f'<span class="num">{100 * probs[c]:.0f}%</span>'
        f'<span class="bar"><i style="width:{100 * probs[c]:.1f}%"></i></span></li>' for c in top)
    fe_caption = "Input after ON/OFF cells" if pipe.in_channels == 2 else "Input after auto-exposure"
    cam_caption = "Where it looked" if has_cam else "Where it looked: no positive evidence"
    if pipe.model_type == "snn":
        work = (f'<div><dt>Spikes / image</dt><dd>{fmt_int(r["spikes_per_img"])}</dd></div>')
        no_spikes = float(r["out_raster"].sum()) == 0
        prob_note = ("No output spikes: the answer comes from the membrane tie-break"
                     if no_spikes else "Probabilities: softmax over output spike counts")
    else:
        work = f'<div><dt>Multiply-adds</dt><dd>{pipe.macs / 1e3:,.0f}k</dd></div>'
        prob_note = "Probabilities: softmax over logits"
    fe_note = (f' (front end {fmt_energy(r["energy_frontend_pJ"])})' if r["energy_frontend_pJ"] > 0 else "")
    tags = " · ".join(info["tags"])
    clean = f"{100 * pipe.clean_accuracy:.1f}%" if pipe.clean_accuracy is not None else "n/a"
    return f"""
<article class="card" style="--accent:{info['color']}">
  <header><span class="chip" aria-hidden="true"></span>
    <div><h3><span class="pid">{pid}</span> {info['name']}</h3><p class="tags">{tags}</p></div></header>
  <div class="tiles two">{tile(base, fe_caption, f'{pid} front-end input')}{tile(over, cam_caption, f'{pid} Grad-CAM')}</div>
  <div class="verdict"><span class="pred">{html.escape(names[pred])}</span>{verdict}</div>
  <ol class="top3" aria-label="Top 3 classes">{bars}</ol>
  <p class="note">{prob_note}</p>
  <dl class="stats">{work}
    <div><dt>Est. energy<sup>*</sup></dt><dd title="Estimate{fe_note}">{fmt_energy(r['energy_pJ'])}</dd></div></dl>
  <p class="note">Clean test accuracy {clean} · seed&nbsp;0 model</p>
</article>"""


def raster_svg(raster: torch.Tensor, ds: str, pid: str, pred: int) -> str:
    T = raster.shape[0]
    names = CLASSES[ds]
    lw, cw, rh, cntw, top = 70, 9, 14, 30, 14
    w, h = lw + T * cw + cntw, 10 * rh + 22 + top
    color = PIPES[pid]["color"]
    parts = [f'<svg viewBox="0 0 {w} {h}" class="raster" role="img" '
             f'aria-label="{pid} output spikes: 10 class neurons over {T} time steps">']
    counts = raster.sum(dim=0).numpy()
    parts.append(f'<text x="{w - 4}" y="10" text-anchor="end" class="axis">spikes</text>')
    for c in range(10):
        y = top + c * rh
        weight = ' font-weight="600"' if c == pred else ""
        cls = "row-pred" if c == pred else "row"
        parts.append(f'<rect class="{cls}" x="{lw - 4}" y="{y + 1}" width="{T * cw + 8}" height="{rh - 2}" rx="4"/>')
        parts.append(f'<text x="{lw - 10}" y="{y + rh / 2 + 4}" text-anchor="end" class="lbl"{weight}>'
                     f'{html.escape(names[c][:11])}</text>')
        for t in np.flatnonzero(raster[:, c].numpy() > 0):
            parts.append(f'<rect x="{lw + t * cw + 2}" y="{y + 3}" width="{cw - 4}" height="{rh - 6}" rx="2" '
                         f'fill="{color}"/>')
        parts.append(f'<text x="{w - 4}" y="{y + rh / 2 + 4}" text-anchor="end" class="cnt"{weight}>'
                     f'{int(counts[c])}</text>')
    parts.append(f'<text x="{lw}" y="{h - 4}" class="axis">time step 1</text>')
    parts.append(f'<text x="{lw + T * cw}" y="{h - 4}" text-anchor="end" class="axis">{T}</text>')
    parts.append("</svg>")
    return "".join(parts)


def scene_html(state: dict, level: int, sigma_read: int, counts: torch.Tensor) -> str:
    ds = state["ds"]
    image, label = current_image(state)
    exposure = float(lowlight.LAMBDA_REF) if level == 0 else float(LEVELS[level])
    fixed = np.clip(counts[0].numpy() / lowlight.LAMBDA_REF, 0, 1)
    auto = np.clip(counts[0].numpy() / exposure, 0, 1)
    if state["source"] == "gallery":
        idx = int(samples()[f"{ds}_test_idx"][state["sample"]])
        src = f"Test image #{idx} · true class <b>{html.escape(CLASSES[ds][label])}</b>"
    elif state["source"] == "draw":
        src = "Your drawing · no label"
    else:
        src = "Uploaded image · <b>outside the training data</b> · no label"
    rn = " + read noise" if sigma_read else ""
    light = "full light" if level == 0 else f"{photons_text(level)} per pixel{rn}"
    return f"""
<section class="scene">
  <div class="tiles three">
    {tile(image[0], "Clean image", "clean image")}
    {tile(fixed, "Fixed-exposure camera", "fixed exposure view", "sensor")}
    {tile(auto, "Auto-exposed photon counts", "auto-exposed noisy image")}
  </div>
  <p class="src">{src}</p>
  <p class="src muted">Light: {light}</p>
</section>"""


def live(state: dict, level: int, noise: bool, show_p6: bool, resample: int):
    ds = state["ds"]
    level = int(level)
    sigma_read = 1 if (noise and level > 0) else 0
    counts = counts_for(state, level, sigma_read, resample)
    _, label = current_image(state)
    photons = LEVELS[level]
    shown = ["P1", "P4", "P5"] + (["P6"] if show_p6 else [])
    seed = None if resample == 0 else int(resample)
    res = {p: run_pipeline(pipeline(ds, p), None, photons, sigma_read, seed, counts=counts) for p in shown}
    cards = "".join(model_card(ds, p, res[p], label) for p in shown)
    cards_html = f'<div class="cards n{len(shown)}">{cards}</div>'

    p4 = pipeline(ds, "P4")
    rp = retina.dataset_params(ds, p4.cfg.get("retina"))
    adapted = retina.local_adapt(counts.unsqueeze(0), rp["sigma_a"], rp["eps_rel"], rp["c_adapt"])[0, 0].numpy()
    on, off = res["P4"]["frontend"].numpy()
    detail = f"""
<section class="detail">
  <div class="panel">
    <h4>Inside the retina front end <span class="pid">P4</span></h4>
    <p class="note">Local adaptation divides each pixel by the brightness around it, so the image keeps
    its contrast as the light drops. ON and OFF cells then respond to edges, like retinal ganglion cells.</p>
    <div class="tiles three">{tile(adapted, "Local adaptation", "locally adapted image")}
      {tile(on, "ON cells", "ON channel")}{tile(off, "OFF cells", "OFF channel")}</div>
  </div>
  <div class="panel">
    <h4>Output spikes over time</h4>
    <p class="note">Each row is one class neuron; the class with the most spikes is the answer.</p>
    <div class="rasters">
      <div><p class="rl"><span class="chip" style="--accent:{PIPES['P1']['color']}"></span>P1 {PIPES['P1']['name']}</p>
        {raster_svg(res['P1']['out_raster'], ds, 'P1', res['P1']['pred'])}</div>
      <div><p class="rl"><span class="chip" style="--accent:{PIPES['P4']['color']}"></span>P4 {PIPES['P4']['name']}</p>
        {raster_svg(res['P4']['out_raster'], ds, 'P4', res['P4']['pred'])}</div>
    </div>
  </div>
</section>"""
    return scene_html(state, level, sigma_read, counts), cards_html, detail


def readout(level: int, noise: bool) -> str:
    level = int(level)
    big = "Clean" if level == 0 else f"{int(LEVELS[level]):,}"
    unit = "full light, no photon noise" if level == 0 else (
        "photon" + ("" if LEVELS[level] == 1 else "s") + " per pixel at full white")
    rn = '<span class="pill neutral">+ read noise</span>' if (noise and level > 0) else ""
    return f'<div class="readout"><span class="big">{big}</span><span class="unit">{unit}</span>{rn}</div>'


# --------------------------------------------------------------------------- light sweep
def sweep(state: dict, noise: bool, show_p6: bool, resample: int):
    ds = state["ds"]
    _, label = current_image(state)
    shown = ["P1", "P4", "P5"] + (["P6"] if show_p6 else [])
    seed = None if resample == 0 else int(resample)
    rows, series = [], {}
    clean_pred = {}
    for p in shown:
        cells, conf = [], []
        for lev in range(len(LEVELS)):
            sr = 1 if (noise and lev > 0) else 0
            counts = counts_for(state, lev, sr, resample)
            r = run_pipeline(pipeline(ds, p), None, LEVELS[lev], sr, seed, counts=counts, with_cam=False)
            if lev == 0:
                clean_pred[p] = r["pred"]
            target = label if label is not None else clean_pred[p]
            conf.append(float(r["probs"][target]))
            ok = None if label is None else r["pred"] == label
            pill = ('<span class="pill neutral">?</span>' if ok is None else
                    '<span class="pill ok">Right</span>' if ok else '<span class="pill bad">Wrong</span>')
            cells.append(f'<td><img class="px" src="{_b64(frontend_view(r["frontend"]))}" alt="">'
                         f'<span class="cp">{html.escape(CLASSES[ds][r["pred"]])}</span>{pill}'
                         f'<span class="cf">{100 * conf[-1]:.0f}%</span></td>')
        series[p] = conf
        info = PIPES[p]
        rows.append(f'<tr><th scope="row"><span class="chip" style="--accent:{info["color"]}"></span>'
                    f'<span class="pid">{p}</span> {info["name"]}</th>{"".join(cells)}</tr>')
    head = "".join(f"<th scope=col>{photons_text(i) if i == 0 else LEVEL_TEXT[i]}</th>" for i in range(len(LEVELS)))
    what = ("confidence in the true class" if label is not None
            else "confidence in each model's clean-light answer (no label)")
    rn = " with read noise" if noise else ""
    grid = f"""
<div class="panel">
  <h4>Predictions at every light level{rn}</h4>
  <p class="note">Each cell: the model's input, its answer, right or wrong, and its {what}.
  Light drops from left (clean) to right (1 photon per pixel). Each cell is one noisy image and one draw
  of rate-coded spikes, so a spiking model can miss a borderline image even in bright light.</p>
  <div class="scroll"><table class="sweep"><thead><tr><th scope=col>Model</th>{head}</tr>
  <tr class="sub"><th></th><th colspan="8">photons per pixel at full white</th></tr></thead>
  <tbody>{"".join(rows)}</tbody></table></div>
</div>"""
    chart = f"""
<div class="panel">
  <h4>Confidence as the light drops</h4>
  <p class="note">The model's {what}. Hover a point for the value.</p>
  {sweep_chart(series)}
</div>"""
    return grid, chart


def sweep_chart(series: dict[str, list[float]]) -> str:
    W, H = 720, 280
    ml, mr, mt, mb = 44, 120, 14, 40
    pw, ph = W - ml - mr, H - mt - mb
    n = len(LEVELS)
    xs = [ml + pw * i / (n - 1) for i in range(n)]

    def y(v):
        return mt + ph * (1 - v)

    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="Confidence versus light level">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{y(g):.1f}" y2="{y(g):.1f}" class="grid"/>')
        out.append(f'<text x="{ml - 8}" y="{y(g) + 4:.1f}" text-anchor="end" class="tick">{int(g * 100)}%</text>')
    for i, x in enumerate(xs):
        out.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" class="tick">{LEVEL_TEXT[i]}</text>')
    out.append(f'<text x="{ml + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" class="axis">'
               f'photons per pixel at full white</text>')
    ends = []
    for p, vals in series.items():
        c = PIPES[p]["color"]
        pts = " ".join(f"{x:.1f},{y(v):.1f}" for x, v in zip(xs, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2" '
                   f'stroke-linejoin="round" stroke-linecap="round"/>')
        for i, (x, v) in enumerate(zip(xs, vals)):
            out.append(f'<circle cx="{x:.1f}" cy="{y(v):.1f}" r="4.5" fill="{c}" class="dot">'
                       f'<title>{p} {PIPES[p]["name"]}: {100 * v:.0f}% at {LEVEL_TEXT[i]}'
                       f'{"" if i == 0 else " photons"}</title></circle>')
        ends.append([y(vals[-1]), p])
    ends.sort()
    for k in range(1, len(ends)):
        ends[k][0] = max(ends[k][0], ends[k - 1][0] + 15)
    if ends and ends[-1][0] > mt + ph:
        ends[-1][0] = mt + ph
        for k in range(len(ends) - 2, -1, -1):
            ends[k][0] = min(ends[k][0], ends[k + 1][0] - 15)
    for yy, p in ends:
        out.append(f'<text x="{ml + pw + 12}" y="{yy + 4:.1f}" class="end">{p} {PIPES[p]["name"]}</text>')
    out.append("</svg>")
    return "".join(out)


# --------------------------------------------------------------------------- results tab
@lru_cache(maxsize=1)
def key_numbers_html() -> str:
    summ = {}
    with open(RESULTS_DIR / "summary_robustness.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            summ[(r["dataset"], r["pipeline"], r["norm_eval"], r["sigma_read"])] = r
    energy: dict[tuple, list] = {}
    with open(RESULTS_DIR / "metrics_all.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["photons"] == "inf" and r["sigma_read"] == "0" and r["norm_eval"] != "fixed":
                energy.setdefault((r["dataset"], r["pipeline"]), []).append(float(r["energy_total_pJ"]))
    native = {"P1": "global", "P4": "local", "P5": "global", "P6": "local"}
    body = []
    for ds in DATASETS:
        for i, p in enumerate(PIPES):
            r0 = summ.get((ds, p, native[p], "0"))
            r1 = summ.get((ds, p, native[p], "1"))
            if r0 is None:
                continue
            e = np.mean(energy[(ds, p)])

            def pct(r, k):
                return f"{100 * float(r[k + '_mean']):.1f} ± {100 * float(r[k + '_std']):.1f}"
            first = f'<th scope="rowgroup" rowspan="4">{DS_LABEL[ds]}</th>' if i == 0 else ""
            body.append(
                f'<tr>{first}<td class="pl"><span class="chip" style="--accent:{PIPES[p]["color"]}"></span>'
                f'<span class="pid">{p}</span> {PIPES[p]["name"]}</td>'
                f'<td>{pct(r0, "clean_acc")}</td><td>{pct(r0, "acc_10ph")}</td><td>{pct(r0, "acc_1ph")}</td>'
                f'<td>{pct(r1, "acc_1ph")}</td><td>{pct(r0, "auc_abs")}</td><td>{fmt_energy(e)}</td></tr>')
    return f"""
<div class="panel">
  <h4>Key numbers</h4>
  <p class="note">Test accuracy in %, mean ± std over 3 training seeds (10,000 test images each).
  AUC = mean accuracy over log light from 1,000 to 1 photon. Energy: estimated per image at clean light,
  mean over seeds. Source: <code>results/summary_robustness.csv</code>, <code>results/metrics_all.csv</code>.</p>
  <div class="scroll"><table class="keys"><thead><tr><th>Dataset</th><th>Pipeline</th><th>Clean</th>
  <th>10 photons</th><th>1 photon</th><th>1 photon + read noise</th><th>AUC</th><th>Est. energy<sup>*</sup></th></tr></thead>
  <tbody>{"".join(body)}</tbody></table></div>
  <p class="note"><sup>*</sup>{ENERGY_NOTE}</p>
</div>"""


FINDINGS = """
<div class="panel findings">
  <h4>What the experiments found</h4>
  <ul>
    <li><b>Normalization is essential.</b> With a fixed-exposure camera every model collapses towards chance
    in the dark; ideal auto-exposure or local adaptation keeps them working.</li>
    <li><b>The retina front end matches ideal auto-exposure without knowing the light level</b>, but does not
    beat it: against the same ON/OFF cells with ideal auto-exposure (P3), local adaptation (P4) is within
    0.2 points of robustness AUC on MNIST and Fashion-MNIST and 1.6 points lower on CIFAR-10.</li>
    <li><b>Spiking models degrade more gently than the plain CNN.</b> The CNN starts higher in full light but
    falls further in the dark (Fashion-MNIST at 1 photon: CNN 50%, standard SNN 73%, retina SNN 68%).</li>
    <li><b>With sensor read noise the retina front end helps most:</b> MNIST at 1 photon, retina SNN 53%
    versus 19% for the standard SNN and 22% for the CNN (mean of 3 seeds).</li>
    <li><b>The spiking models are not cheaper here</b> by the energy estimate: these small rate-coded networks
    spend more estimated energy per image than the CNN.</li>
  </ul>
</div>"""


def fig6(ds: str) -> str:
    return str(FIG_DIR / f"fig6_xai_{ds}.png")


# --------------------------------------------------------------------------- drawing / upload
def from_canvas(value) -> np.ndarray | None:
    """Sketchpad drawing -> MNIST-style 28x28 image (white digit on black, centred by mass)."""
    if value is None:
        return None
    arr = value.get("composite") if isinstance(value, dict) else value
    if arr is None:
        return None
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 3:
        alpha = a[..., 3] / 255.0 if a.shape[2] == 4 else 1.0
        a = a[..., :3].mean(axis=2) * alpha
    a = a / 255.0
    if a.mean() > 0.5:
        a = 1.0 - a
    ys, xs = np.nonzero(a > 0.1)
    if len(ys) < 5:
        return None
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = 20.0 / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS),
                       dtype=np.float32) / 255.0
    out = np.zeros((28, 28), dtype=np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    tot = out.sum()
    if tot > 0:
        cy = (out.sum(axis=1) * np.arange(28)).sum() / tot
        cx = (out.sum(axis=0) * np.arange(28)).sum() / tot
        out = np.roll(out, (int(round(13.5 - cy)), int(round(13.5 - cx))), axis=(0, 1))
    return np.clip(out, 0, 1)[None]


def from_upload(arr, ds: str) -> np.ndarray | None:
    """Uploaded picture -> grayscale, centre-cropped, resized to the dataset format. For the
    dark-background datasets (MNIST, Fashion-MNIST) a light background is inverted."""
    if arr is None:
        return None
    img = Image.fromarray(np.asarray(arr)).convert("L")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    size = 32 if ds == "cifar10g" else 28
    a = np.asarray(img.resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0
    if ds in ("mnist", "fmnist") and a.mean() > 0.5:
        a = 1.0 - a
    return a[None]


# --------------------------------------------------------------------------- UI
def gallery_items(ds: str):
    imgs, labels = samples()[f"{ds}_images"], samples()[f"{ds}_labels"]
    out = []
    for im, lab in zip(imgs, labels):
        u8 = (np.clip(im[0], 0, 1) * 255).astype(np.uint8)
        out.append((Image.fromarray(u8).resize((u8.shape[1] * 3, u8.shape[0] * 3), Image.NEAREST),
                    CLASSES[ds][int(lab)]))
    return out


def featured_choices(ds: str):
    out = []
    for k, f in enumerate(featured()[ds]):
        rn = " + read noise" if f["sigma_read"] else ""
        lev = "clean light" if f["photons"] == "inf" else f"{f['photons']} photon" + ("" if f["photons"] == "1" else "s")
        out.append((f"{KIND_TEXT[f['kind']]} · {lev}{rn}", k))
    return out


THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.neutral, neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_md, text_size=gr.themes.sizes.text_md,
).set(
    body_background_fill="#f6f5f1", body_text_color="#1a1917", body_text_color_subdued="#5c5a55",
    background_fill_primary="#ffffff", background_fill_secondary="#f6f5f1",
    block_background_fill="#ffffff", block_border_color="#e6e3dc", block_border_width="1px",
    block_shadow="0 1px 2px rgba(26,25,23,.05), 0 10px 28px -18px rgba(26,25,23,.18)",
    block_radius="14px", block_label_text_color="#5c5a55", block_title_text_color="#1a1917",
    border_color_primary="#e6e3dc", border_color_accent="#1a1917",
    color_accent="#1a1917", color_accent_soft="#efede7",
    slider_color="#1a1917", checkbox_background_color_selected="#1a1917",
    checkbox_border_color_selected="#1a1917",
    button_primary_background_fill="#1a1917", button_primary_background_fill_hover="#34322e",
    button_primary_text_color="#ffffff", button_secondary_background_fill="#ffffff",
    button_secondary_background_fill_hover="#f1efe9", button_secondary_border_color="#d9d5cc",
    input_background_fill="#ffffff", input_border_color="#d9d5cc",
)

CSS = (Path(__file__).resolve().parent / "style.css").read_text()

INTRO = """
<header class="hero">
  <h1>Seeing in the Dark</h1>
  <p>Does the retina's light adaptation make spiking vision robust in low light? Pick an image, dim the
  light, and watch a standard spiking network, a retina-inspired spiking network and a conventional CNN
  classify it. Every result here is computed live by the trained models on this computer's CPU.</p>
</header>"""


def build_app() -> gr.Blocks:
    ds0 = "mnist"
    st0 = default_state(ds0)
    f0 = featured()[ds0][0]
    lev0 = LEVEL_TEXT.index(f0["photons"]) if f0["photons"] != "inf" else 0
    with gr.Blocks(title="Seeing in the Dark: live demo", fill_width=True) as app:
        state = gr.State(st0)
        resample = gr.State(0)
        gr.HTML(INTRO, js_on_load=None)
        with gr.Tabs():
            # ---------------------------------------------------------------- tab 1
            with gr.Tab("Live comparison", id="live"):
                with gr.Row(equal_height=False, elem_classes="controls"):
                    with gr.Column(scale=5, min_width=320):
                        dataset = gr.Radio(list(DS_LABEL.values()), value=DS_LABEL[ds0], label="Dataset",
                                           elem_classes="seg")
                        feat = gr.Dropdown(featured_choices(ds0), value=0, label="Featured examples",
                                           info="Chosen from the evaluation and re-checked live")
                    with gr.Column(scale=7, min_width=360):
                        light = gr.Slider(0, 7, value=lev0, step=1, label="Light level",
                                          info="Drag right to dim the light", elem_classes="light-slider")
                        gr.HTML('<div class="ticks">' + "".join(f"<span>{t}</span>" for t in LEVEL_TEXT)
                                + "</div>", js_on_load=None)
                        with gr.Row(elem_classes="toggles"):
                            noise = gr.Checkbox(value=bool(f0["sigma_read"]), label="Read noise (σ = 1 photon)")
                            show_p6 = gr.Checkbox(value=False, label="Add P6 retina CNN")
                            resample_btn = gr.Button("Resample noise", size="sm", variant="secondary",
                                                     elem_classes="press")
                    with gr.Column(scale=3, min_width=200):
                        level_readout = gr.HTML(readout(lev0, bool(f0["sigma_read"])), js_on_load=None)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        scene = gr.HTML(js_on_load=None)
                        with gr.Tabs(elem_classes="source-tabs"):
                            with gr.Tab("Gallery"):
                                gallery = gr.Gallery(gallery_items(ds0), columns=8, height=300, allow_preview=False,
                                                     show_label=False, object_fit="contain",
                                                     elem_classes="picker")
                            with gr.Tab("Draw a digit"):
                                draw_note = gr.HTML('<p class="note">Draw one digit, large, in the middle. '
                                                    'Drawing uses the MNIST models.</p>', js_on_load=None)
                                pad = gr.Sketchpad(value=np.zeros((280, 280), dtype=np.uint8), image_mode="L",
                                                   canvas_size=(280, 280), fixed_canvas=True, layers=False,
                                                   brush=gr.Brush(colors=["#ffffff"], default_size=20,
                                                                  color_mode="fixed"),
                                                   transforms=(), show_label=False, type="numpy", elem_id="pad")
                            with gr.Tab("Upload"):
                                gr.HTML('<p class="note">Your picture is converted to grayscale and resized to '
                                        'the dataset format. It is outside the training data, so expect '
                                        'mistakes.</p>', js_on_load=None)
                                upload = gr.Image(type="numpy", sources=["upload", "clipboard"],
                                                  show_label=False, height=220, elem_id="upload")
                    with gr.Column(scale=9, min_width=600):
                        cards = gr.HTML(js_on_load=None)
                detail = gr.HTML(js_on_load=None)
                gr.HTML(f'<p class="note foot"><sup>*</sup>{ENERGY_NOTE}</p>', js_on_load=None)

            # ---------------------------------------------------------------- tab 2
            with gr.Tab("Light sweep", id="sweep"):
                gr.HTML('<p class="lede">Runs the image chosen on the Live comparison tab through all eight '
                        'light levels, with the same dataset, read-noise and P6 settings.</p>', js_on_load=None)
                sweep_btn = gr.Button("Run the light sweep", variant="primary", elem_classes="press cta")
                sweep_grid = gr.HTML(js_on_load=None)
                sweep_chart_html = gr.HTML(js_on_load=None)

            # ---------------------------------------------------------------- tab 3
            with gr.Tab("Results", id="results"):
                gr.HTML(FINDINGS, js_on_load=None)
                gr.HTML(key_numbers_html(), js_on_load=None)
                gr.HTML('<h4 class="figcap">Fig 3 · Accuracy as the light drops (mean ± std over 3 seeds)</h4>',
                        js_on_load=None)
                gr.Image(str(FIG_DIR / "fig3_accuracy_vs_light.png"), show_label=False, interactive=False,
                         buttons=["fullscreen"], elem_classes="fig")
                gr.HTML('<h4 class="figcap">Fig 5 · Spikes and estimated energy per image</h4>', js_on_load=None)
                gr.Image(str(FIG_DIR / "fig5_efficiency.png"), show_label=False, interactive=False,
                         buttons=["fullscreen"], elem_classes="fig")
                gr.HTML('<h4 class="figcap">Fig 6 · Grad-CAM attention by pipeline and light level</h4>',
                        js_on_load=None)
                fig6_ds = gr.Radio(list(DS_LABEL.values()), value=DS_LABEL[ds0], show_label=False,
                                   elem_classes="seg")
                fig6_img = gr.Image(fig6(ds0), show_label=False, interactive=False, buttons=["fullscreen"],
                                    elem_classes="fig")

        # ------------------------------------------------------------------- events
        live_inputs = [state, light, noise, show_p6, resample]
        live_outputs = [scene, cards, detail]
        quiet = {"show_progress": "hidden", "trigger_mode": "always_last"}

        def on_dataset(label):
            ds = DS_BY_LABEL[label]
            st = default_state(ds)
            f = featured()[ds][0]
            lev = 0 if f["photons"] == "inf" else LEVEL_TEXT.index(f["photons"])
            mnist = ds == "mnist"
            note = ('<p class="note">Draw one digit, large, in the middle. Drawing uses the MNIST models.</p>'
                    if mnist else '<p class="note">Drawing works with the MNIST models. Switch the dataset to '
                    'MNIST digits to draw.</p>')
            return (st, 0, gr.Gallery(value=gallery_items(ds), selected_index=None),
                    gr.Dropdown(choices=featured_choices(ds), value=0), lev, bool(f["sigma_read"]),
                    note, gr.Sketchpad(visible=mnist))

        dataset.change(on_dataset, dataset, [state, resample, gallery, feat, light, noise, draw_note, pad],
                       show_progress="hidden").then(live, live_inputs, live_outputs, **quiet)

        def on_feat(k, st):
            if k is None:
                return st, gr.skip(), gr.skip(), 0
            f = featured()[st["ds"]][int(k)]
            st = {"ds": st["ds"], "source": "gallery", "sample": int(f["sample"]), "image": None}
            lev = 0 if f["photons"] == "inf" else LEVEL_TEXT.index(f["photons"])
            return st, lev, bool(f["sigma_read"]), 0

        feat.input(on_feat, [feat, state], [state, light, noise, resample], show_progress="hidden").then(
            live, live_inputs, live_outputs, **quiet)

        def on_pick(st, evt: gr.SelectData):
            return {"ds": st["ds"], "source": "gallery", "sample": int(evt.index), "image": None}, 0

        gallery.select(on_pick, state, [state, resample], show_progress="hidden").then(
            live, live_inputs, live_outputs, **quiet)

        def on_draw(value, st):
            if st["ds"] != "mnist":
                return gr.skip()
            img = from_canvas(value)
            if img is None:
                return gr.skip()
            return {"ds": "mnist", "source": "draw", "sample": st["sample"], "image": img.tolist()}

        pad.input(on_draw, [pad, state], state, show_progress="hidden", trigger_mode="always_last").then(
            live, live_inputs, live_outputs, **quiet)

        def on_upload(arr, st):
            img = from_upload(arr, st["ds"])
            if img is None:
                return gr.skip()
            return {"ds": st["ds"], "source": "upload", "sample": st["sample"], "image": img.tolist()}

        upload.change(on_upload, [upload, state], state, show_progress="hidden").then(
            live, live_inputs, live_outputs, **quiet)

        light.change(live, live_inputs, live_outputs, **quiet)
        light.change(readout, [light, noise], level_readout, **quiet)
        noise.change(live, live_inputs, live_outputs, **quiet)
        noise.change(readout, [light, noise], level_readout, **quiet)
        show_p6.change(live, live_inputs, live_outputs, **quiet)
        resample_btn.click(lambda k: k + 1, resample, resample, show_progress="hidden").then(
            live, live_inputs, live_outputs, **quiet)
        sweep_btn.click(sweep, [state, noise, show_p6, resample], [sweep_grid, sweep_chart_html],
                        show_progress="minimal")
        fig6_ds.change(lambda lab: fig6(DS_BY_LABEL[lab]), fig6_ds, fig6_img, show_progress="hidden")
        app.load(live, live_inputs, live_outputs, show_progress="hidden")
    return app


def warm_up() -> None:
    """Load every model once so the first click is fast."""
    for ds in DATASETS:
        for p in PIPES:
            pipeline(ds, p)
    samples()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Seeing in the Dark: live demo (CPU, offline)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args(argv)
    warm_up()
    app = build_app()
    app.queue(default_concurrency_limit=1)
    app.launch(server_name=args.host, server_port=args.port, inbrowser=not args.no_browser,
               theme=THEME, css=CSS, footer_links=[], allowed_paths=[str(FIG_DIR)], show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

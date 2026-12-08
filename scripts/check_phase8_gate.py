"""Phase 8 Exit Gate checker (plan §5, Phase 8).

    python scripts/check_phase8_gate.py [--no-data]

Checks
  1. The Phase 8 files exist (src/inference.py, demo app, pinned demo requirements, demo script, assets,
     backup recording); the frozen configs are still FROZEN.
  2. Demo assets: 100 test images per dataset including the 16 XAI images, the evaluation's noisy counts for every
     level, and featured examples per dataset (P4 right / P1 wrong at <= 10 photons, and one where every model fails)
     that behave as described when run through the app's own code path.
  3. (data) Consistency: accuracy through src/inference.py on 500 MNIST test images per light level is within
     1.0 point of the evaluation on the same images, for P1, P4 and P5.
  4. Speed: one image through each shown pipeline (P1, P4, P5, P6), Grad-CAM included, under 1 s for MNIST and
     Fashion-MNIST and under 3 s for CIFAR-10 on this CPU.
  5. All three tabs work for every dataset (Live comparison, Light sweep, Results built from the app functions).
  6. The app starts with outbound network blocked and serves its page (offline check).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
RESULTS: list[tuple[bool, str]] = []
DATASETS = ("mnist", "fmnist", "cifar10g")


def check(ok: bool, msg: str) -> None:
    RESULTS.append((bool(ok), msg))
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}")


def files() -> None:
    need = ["src/inference.py", "demo/app.py", "demo/style.css", "demo/requirements.txt", "demo/DEMO_SCRIPT.md",
            "demo/assets/samples.npz", "demo/assets/featured.json", "demo/demo_walkthrough.mp4",
            "scripts/build_demo_assets.py", "tests/test_inference.py", "tests/test_demo_app.py"]
    missing = [f for f in need if not (REPO / f).exists() or (REPO / f).stat().st_size == 0]
    check(not missing, f"all {len(need)} Phase 8 files present" + (f"; missing: {missing}" if missing else ""))
    req = (REPO / "demo" / "requirements.txt").read_text()
    check("gradio==" in req, "demo/requirements.txt pins the Gradio version")
    import yaml
    st = {n: yaml.safe_load((REPO / "configs" / n).read_text()).get("status") for n in ("retina.yaml", "xai_images.yaml")}
    check(all(v == "FROZEN" for v in st.values()), f"frozen configs still FROZEN: {st}")


def assets() -> None:
    import numpy as np
    import yaml
    from demo import app

    z = np.load(REPO / "demo" / "assets" / "samples.npz")
    feats = json.loads((REPO / "demo" / "assets" / "featured.json").read_text())
    xai = yaml.safe_load((REPO / "configs" / "xai_images.yaml").read_text())["indices"]
    for ds in DATASETS:
        idx = set(z[f"{ds}_test_idx"].tolist())
        levels = [k for k in z.files if k.startswith(f"{ds}_counts_")]
        check(len(idx) == 100 and set(xai[ds]) <= idx and len(levels) == 14,
              f"{ds}: 100 samples incl. the 16 XAI images, noisy counts for 14 (level, read noise) pairs")
        kinds = [(f["kind"], f["photons"]) for f in feats[ds]]
        win = any(k == "retina_wins" and p != "inf" and float(p) <= 10 for k, p in kinds)
        fail = any(k == "all_fail" for k, _ in kinds)
        bad = []
        for f in feats[ds]:
            state = {"ds": ds, "source": "gallery", "sample": f["sample"], "image": None}
            level = 0 if f["photons"] == "inf" else app.LEVEL_TEXT.index(f["photons"])
            counts = app.counts_for(state, level, f["sigma_read"], 0)
            for pid, want in f["preds"].items():
                r = app.run_pipeline(app.pipeline(ds, pid), None, app.LEVELS[level], f["sigma_read"], None,
                                     counts=counts, with_cam=False)
                if r["pred"] != want:
                    bad.append((f["kind"], pid))
        check(win and fail and not bad,
              f"{ds}: featured examples {kinds} (P4 right / P1 wrong at <= 10 ph: {win}; every model fails: {fail}); "
              f"reproduced through the app: {not bad}")


def consistency() -> None:
    import numpy as np
    from src import lowlight
    from src.encoding import eval_generator
    from src.evaluate import preds_key
    from src.inference import load_pipeline, run_batch

    for pid in ("P1", "P4", "P5"):
        pipe = load_pipeline("mnist", pid)
        preds = np.load(REPO / "runs" / f"mnist_{pid}_s0" / "preds.npz")
        gaps, agree = [], []
        for photons, r in lowlight.all_levels():
            counts, labels = lowlight.get_lowlight("mnist", "test", photons, r)
            y = labels[:500].numpy()
            ours = run_batch(pipe, counts[:500], photons, eval_generator(7))["pred"].numpy()
            ref = preds[preds_key(photons, r, pipe.frontend.norm)][:500].astype(np.int64)
            gaps.append(abs((ours == y).mean() - (ref == y).mean()))
            agree.append((ours == ref).mean())
        check(max(gaps) <= 0.010, f"consistency mnist {pid}: max accuracy gap {100 * max(gaps):.2f} pt over 15 levels "
                                  f"(<= 1.0); per-image agreement >= {100 * min(agree):.1f}%")


def speed() -> None:
    import torch
    from demo import app

    for ds, limit in (("mnist", 1.0), ("fmnist", 1.0), ("cifar10g", 3.0)):
        img = torch.as_tensor(app.sample_image(ds, 0))
        worst = 0.0
        for pid in app.PIPES:
            pipe = app.pipeline(ds, pid)
            app.run_pipeline(pipe, img, 3)
            t0 = time.perf_counter()
            for _ in range(5):
                app.run_pipeline(pipe, img, 3)
            worst = max(worst, (time.perf_counter() - t0) / 5)
        check(worst < limit, f"speed {ds}: slowest pipeline {1000 * worst:.0f} ms per image incl. Grad-CAM (< {limit:.0f} s)")


def tabs() -> None:
    from demo import app

    for ds in DATASETS:
        st = app.default_state(ds)
        t0 = time.perf_counter()
        _, cards, detail = app.live(st, 7, True, True, 0)
        live_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        grid, chart = app.sweep(st, True, True, 0)
        sweep_s = time.perf_counter() - t0
        ok = cards.count('class="card"') == 4 and "<svg" in detail and grid.count("<tr>") == 5 and "<polyline" in chart
        check(ok, f"{ds}: Live comparison ({live_s:.2f} s for 4 models) and Light sweep ({sweep_s:.2f} s) render")
    figs = [app.FIG_DIR / f for f in ("fig3_accuracy_vs_light.png", "fig5_efficiency.png")]
    figs += [Path(app.fig6(ds)) for ds in DATASETS]
    check(all(f.exists() for f in figs) and app.key_numbers_html().count("<tr>") == 13,
          "Results tab: Figs 3, 5, 6 (3 datasets) and the key-numbers table (12 rows)")


def offline() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ)
    dead = "http://127.0.0.1:9"
    env.update({"HTTP_PROXY": dead, "HTTPS_PROXY": dead, "http_proxy": dead, "https_proxy": dead,
                "ALL_PROXY": dead, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
    proc = subprocess.Popen([sys.executable, "-m", "demo.app", "--no-browser", "--port", str(port)], cwd=REPO,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    ok, t0 = False, time.time()
    try:
        while time.time() - t0 < 90 and proc.poll() is None:
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    ok = r.status == 200 and b"Seeing in the Dark" in r.read()
                    break
            except OSError:
                time.sleep(1)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    check(ok, f"app starts with outbound network blocked and serves its page ({time.time() - t0:.0f} s to first page)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-data", action="store_true", help="skip the consistency check (needs the dataset downloads)")
    args = ap.parse_args(argv)
    files()
    assets()
    if args.no_data:
        print("[SKIP] consistency (needs data/)")
    else:
        consistency()
    speed()
    tabs()
    offline()
    n_ok = sum(ok for ok, _ in RESULTS)
    print(f"\nRESULT: {'PASS' if n_ok == len(RESULTS) else 'FAIL'} ({n_ok}/{len(RESULTS)} checks)")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())

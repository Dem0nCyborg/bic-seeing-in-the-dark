"""Smoke tests for the live demo app (demo/app.py, plan Phase 8). Skipped if Gradio is not installed."""
from __future__ import annotations

import json

import numpy as np
import pytest

gr = pytest.importorskip("gradio")

from demo import app  # noqa: E402
from src.utils import REPO_ROOT  # noqa: E402

ASSETS = REPO_ROOT / "demo" / "assets"


def test_assets_have_100_samples_and_featured_examples():
    z = np.load(ASSETS / "samples.npz")
    feats = json.loads((ASSETS / "featured.json").read_text())
    for ds, size in (("mnist", 28), ("fmnist", 28), ("cifar10g", 32)):
        assert z[f"{ds}_images"].shape == (100, 1, size, size)
        assert len(set(z[f"{ds}_test_idx"].tolist())) == 100
        assert z[f"{ds}_counts_p1_r0"].shape == (100, 1, size, size)
        assert z[f"{ds}_counts_p1_r1"].shape == (100, 1, size, size)
        kinds = {f["kind"] for f in feats[ds]}
        assert {"retina_wins", "all_fail"} <= kinds
        for f in feats[ds]:
            assert int(z[f"{ds}_test_idx"][f["sample"]]) == f["test_index"]
            assert int(z[f"{ds}_labels"][f["sample"]]) == f["label"]


@pytest.mark.parametrize("ds", ["mnist", "fmnist", "cifar10g"])
def test_featured_examples_behave_as_described_in_the_app(ds):
    """Each featured example, run through the app's own path, gives the predictions it was chosen for."""
    for k, f in enumerate(app.featured()[ds]):
        state = {"ds": ds, "source": "gallery", "sample": f["sample"], "image": None}
        level = 0 if f["photons"] == "inf" else app.LEVEL_TEXT.index(f["photons"])
        counts = app.counts_for(state, level, f["sigma_read"], 0)
        for pid, want in f["preds"].items():
            r = app.run_pipeline(app.pipeline(ds, pid), None, app.LEVELS[level], f["sigma_read"], None,
                                 counts=counts, with_cam=False)
            assert r["pred"] == want, (ds, k, pid)


@pytest.mark.parametrize("ds", ["mnist", "fmnist", "cifar10g"])
def test_live_and_sweep_render(ds):
    state = app.default_state(ds)
    for level in (0, 7):
        scene, cards, detail = app.live(state, level, True, True, 0)
        assert cards.count('class="card"') == 4 and "Est. energy" in cards
        assert "<svg" in detail and "ON cells" in detail
    scene, cards, _ = app.live(state, 5, False, False, 3)
    assert cards.count('class="card"') == 3
    grid, chart = app.sweep(state, False, False, 0)
    assert grid.count("<tr>") == 4 and chart.count("<polyline") == 3


def test_drawn_and_uploaded_images():
    canvas = np.zeros((280, 280), dtype=np.uint8)
    canvas[60:220, 130:150] = 255                      # a "1"
    img = app.from_canvas({"background": None, "layers": [], "composite": canvas})
    assert img.shape == (1, 28, 28) and img.max() > 0.5
    state = {"ds": "mnist", "source": "draw", "sample": 0, "image": img.tolist()}
    _, cards, _ = app.live(state, 3, False, False, 0)
    assert "No label" in cards
    assert app.from_canvas({"composite": np.zeros((280, 280), dtype=np.uint8)}) is None
    up = app.from_upload(np.full((50, 80, 3), 240, dtype=np.uint8), "fmnist")
    assert up.shape == (1, 28, 28) and up.max() < 0.1          # light background inverted
    assert app.from_upload(np.zeros((40, 40, 3), dtype=np.uint8), "cifar10g").shape == (1, 32, 32)


def test_build_app_and_results_tab():
    assert isinstance(app.build_app(), gr.Blocks)
    keys = app.key_numbers_html()
    assert keys.count("<tr>") == 13 and "µJ" in keys

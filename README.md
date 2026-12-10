# Seeing in the Dark

**Does the retina's light adaptation make spiking vision robust in low light?**

Course project for 525 Brain-Inspired Computing (Prof. Konstantinos Michmizos), Rutgers, Fall 2026.
Team: Chandan Bhopi, Rithvika Sapalya, Pranjali Chavan, Riya Bankar.
Report: [`report/Seeing_in_the_Dark_report.pdf`](report/Seeing_in_the_Dark_report.pdf) (Word version next to it).

We build spiking neural networks (SNNs) whose input stage copies two retinal mechanisms, local light
adaptation (divisive normalization by the local mean) and ON/OFF centre-surround filtering (difference of
Gaussians). We test them on MNIST, Fashion-MNIST and grayscale CIFAR-10 images made dark with a Poisson
photon-noise model (1000 down to 1 photon per white pixel) and compare them with standard spike encodings
and a conventional CNN in accuracy, spikes and estimated energy. Seven pipelines differ one ingredient at a
time, so each research question has a clean comparison. All 57 models (3 seeds each) are trained on clean
images only and tested at every light level.

**Answers in one line each** (details and confidence intervals in the report and in `report/findings.md`):

| RQ | Question | Answer |
|---|---|---|
| RQ1 | Local adaptation vs global normalization (P4 − P3, P7 − P1) | Not supported against ideal auto-exposure: ΔAUC −0.09 / −0.14 / −1.61 pts (MNIST / F-MNIST / CIFAR) |
| RQ2 | ON/OFF filtering (P3 − P1): fewer spikes? more robust? | No spike saving on digits and clothing (+24 % / +17 % network spikes); helps mainly with read noise |
| RQ3 | Same retina input, SNN vs CNN (P4 − P6) | SNN better at 1 photon (+0.40 / +7.12 / +2.99 pts), worse when bright, higher estimated energy |
| RQ4 | Do robust models keep attribution on the object? | Not resolved: Grad-CAM precision is near chance for every pipeline |

The standard CNN (P5) is the least robust design: on CIFAR-10 the retina SNN P4 beats it by +12.58 AUC points.

## Key results

Mean ± std over 3 seeds, pure shot noise (sigma_read = 0), native normalization. AUC = mean accuracy over
log10(photons) from 1000 to 1. Robustness score = light level where accuracy first drops below 90 % of clean
(lower is better). Energy figures are **estimates** (Horowitz 2014, 45 nm: 0.9 pJ per synaptic operation,
4.6 pJ per MAC), not hardware measurements. Full table with CIs: `results/figures/fig4_robustness_table.md`.

| Dataset | Pipeline | Clean acc (%) | Acc at 1 photon (%) | Robustness score (photons) | AUC (%) | Est. energy, clean (µJ) |
|---|---|---|---|---|---|---|
| MNIST | P1 SNN rate | 98.68 ± 0.10 | 91.77 ± 1.88 | ≤ 1 | 97.96 ± 0.18 | 5.66 |
| MNIST | P4 SNN retina | 98.22 ± 0.10 | 95.46 ± 0.39 | ≤ 1 | 97.89 ± 0.13 | 11.68 |
| MNIST | P5 CNN | 99.04 ± 0.14 | 87.58 ± 4.51 | 1.3 ± 0.3 | 97.88 ± 0.33 | 3.64 |
| MNIST | P6 CNN retina | 98.77 ± 0.08 | 95.06 ± 0.94 | ≤ 1 | 98.34 ± 0.17 | 8.00 |
| Fashion-MNIST | P1 SNN rate | 85.44 ± 0.42 | 73.27 ± 0.74 | 1.6 ± 0.1 | 83.57 ± 0.49 | 8.56 |
| Fashion-MNIST | P4 SNN retina | 85.31 ± 0.21 | 68.17 ± 1.91 | 2.1 ± 0.2 | 82.90 ± 0.08 | 13.54 |
| Fashion-MNIST | P5 CNN | 90.22 ± 0.28 | 50.12 ± 2.17 | 11.9 ± 2.5 | 80.46 ± 1.05 | 3.64 |
| Fashion-MNIST | P6 CNN retina | 88.73 ± 0.28 | 61.05 ± 3.03 | 3.9 ± 0.8 | 83.99 ± 0.33 | 8.00 |
| CIFAR-10 (gray) | P1 SNN rate | 47.02 ± 0.33 | 24.07 ± 1.04 | 8.0 ± 0.7 | 42.74 ± 0.17 | 49.25 |
| CIFAR-10 (gray) | P4 SNN retina | 50.89 ± 0.70 | 19.68 ± 0.18 | 31.6 ± 5.1 | 41.25 ± 0.79 | 53.31 |
| CIFAR-10 (gray) | P5 CNN | 69.72 ± 0.78 | 10.16 ± 0.26 | 764 ± 131 | 28.68 ± 3.23 | 44.86 |
| CIFAR-10 (gray) | P6 CNN retina | 59.13 ± 0.17 | 16.70 ± 0.38 | 71.8 ± 9.0 | 43.55 ± 0.89 | 52.27 |

![Accuracy vs light level](results/figures/fig3_accuracy_vs_light.png)

### Pipelines

| ID | Normalization | ON/OFF (DoG) | Encoding | Model | Role |
|---|---|---|---|---|---|
| P1 | global (ideal auto-exposure) | no | rate | SNN | standard SNN baseline |
| P2 | global | no | latency | SNN | temporal-coding baseline |
| P3 | global | yes | rate | SNN | ON/OFF filtering alone |
| P4 | local adaptation | yes | rate | SNN | full retina SNN |
| P5 | global | no | none | CNN | conventional control |
| P6 | local adaptation | yes | none | CNN | P4 input without spikes |
| P7 | local adaptation | no | rate | SNN | adaptation without ON/OFF |

P1 and P5 are also evaluated with fixed exposure (P1-fixed, P5-fixed). CIFAR-10 runs P1, P3, P4, P5 and P6
(compressed schedule). Frozen retina parameters (tuned once on Fashion-MNIST validation data):
sigma_c = 1.4, sigma_s = 2.8, sigma_a = 4, eps_rel = 0.1 (`configs/retina.yaml`).

## Install

Python 3.12 (3.13 also works). All versions are pinned so the simulated noise is identical on every machine.

```bash
git clone https://github.com/Dem0nCyborg/bic-seeing-in-the-dark.git
cd bic-seeing-in-the-dark
conda create -n bic python=3.12 -y
conda activate bic
pip install -r demo/requirements.txt
```

`demo/requirements.txt` installs the project requirements (`requirements.txt`) plus Gradio for the demo.
A plain venv works too (`python3.12 -m venv .venv && source .venv/bin/activate`). On a CPU-only Linux machine,
install the CPU build of PyTorch first:
`pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu`.
On a CUDA 12.9 GPU cluster use `--index-url https://download.pytorch.org/whl/cu129` instead.

## Reproduce

Everything below runs on a laptop CPU. The trained models (`runs/`), per-image predictions and all result
CSVs are committed, so no training is needed to check the results.

| Step | Command | Runtime (CPU) |
|---|---|---|
| Fast tests (what CI runs) | `pytest -m "not data"` | about 1 min (423 tests) |
| All figures and tables from the committed CSVs, no download | `python scripts/make_all_figures.py --no-data` | under 1 min |
| Download the datasets (about 230 MB into `data/`, git-ignored) | `python -c "from src.data import download_all; download_all()"` | about 1 min |
| Every figure, table and statistic, incl. Figs 1-2 and the bootstrap | `python scripts/make_all_figures.py` | under 5 min |
| Full test suite incl. dataset and noise-checksum tests | `pytest` | a few minutes |
| Live demo | `python -m demo.app` | starts in seconds |

Figures and tables are written to `results/figures/`; the statistics to `results/summary_robustness.csv`
and `results/stats_comparisons.csv`.

**Retraining** (optional, GPU recommended). One run:

```bash
python -m src.train    --dataset fmnist --pipeline P4 --seed 0     # -> runs/fmnist_P4_s0/ (model.pt, train_log.csv, config.yaml)
python -m src.evaluate --run runs/fmnist_P4_s0                      # -> eval.csv, preds.npz (all light levels)
```

The full sweep (`scripts/sweep.py`, locally or as a Slurm array with `--slurm`) skips finished runs:

```bash
python scripts/sweep.py --datasets mnist fmnist --pipelines P1 P2 P3 P4 P5 P6 P7 --seeds 0 1 2 --resume
python scripts/sweep.py --datasets cifar10g --pipelines P1 P3 P4 P5 P6 --seeds 0 1 2 --resume
python scripts/collect_results.py      # -> results/metrics_all.csv
python -m src.analysis                 # -> robustness scores, AUCs, paired bootstrap
python scripts/run_xai.py precision    # Grad-CAM attribution precision (also: images, deletion, cams)
```

Measured training time on the cluster GPUs (NVIDIA A100 / L40S, sum of epoch times): MNIST 21 runs about
40 min in total (at most 4 min per run), Fashion-MNIST 21 runs about 1.8 h (at most 9 min), CIFAR-10 15 runs
about 1.9 h (at most 16 min). Evaluation draws its spikes from a fixed-seed CPU generator, so `eval.csv` is
identical on CPU and GPU.

## Live demo

A browser app that runs the trained seed-0 models live on a laptop CPU, offline after install. Pick a test
image (or draw a digit, or upload a picture), dim the light, and compare the standard SNN (P1), the retina
SNN (P4) and the CNN (P5), optionally the retina CNN (P6): front-end input, prediction with top-3
probabilities, Grad-CAM, spikes and estimated energy, plus P4's ON/OFF maps and output spike rasters.
Tabs: Live comparison, Light sweep, Results. No dataset download needed.

```bash
python -m demo.app        # opens http://127.0.0.1:7860 (options: --port, --no-browser)
```

![Live demo: MNIST test image 882 at 10 photons; the retina SNN is right, the standard SNN and the CNN are wrong](demo/screenshot.png)

- 3-minute walkthrough: `demo/DEMO_SCRIPT.md`; recorded walkthrough: `demo/demo_walkthrough.mp4`.
- Every model answers in well under 1 s per image on a laptop CPU (13-41 ms including Grad-CAM).

## Repository map

| Path | Contents |
|---|---|
| `src/data.py`, `src/lowlight.py` | datasets and splits; deterministic photon-noise model, fixed and global normalization |
| `src/retina.py`, `src/pipelines.py` | DoG ON/OFF filtering, local adaptation; pipeline registry P1-P8 and front ends |
| `src/encoding.py`, `src/models.py` | rate and latency encoders; SNN and CNN models, spike, SynOps and MAC counting |
| `src/train.py`, `src/evaluate.py` | training (early stopping, resume) and evaluation at all light levels with energy estimates |
| `src/xai.py`, `src/analysis.py` | Grad-CAM, attribution precision, deletion; robustness score, AUC, paired bootstrap |
| `src/inference.py` | single-image API used by the demo |
| `configs/` | `base.yaml`, per-dataset and per-pipeline configs, frozen `retina.yaml`, `xai_images.yaml`, split indices |
| `scripts/` | figures (`make_all_figures.py`, `fig_*.py`), sweep and Slurm jobs, XAI runs, tuning, phase gate checkers |
| `tests/` | pytest suite (`@pytest.mark.data` tests need the dataset download); noise checksums |
| `runs/` | one folder per trained model: `config.yaml`, `model.pt`, `train_log.csv`, `eval.csv`, `preds.npz` |
| `results/` | `metrics_all.csv` (all evaluations), robustness and statistics CSVs, XAI CSVs, `figures/` |
| `demo/` | Gradio app, assets, demo script, screenshot and recording |
| `report/` | final report (PDF, Word) and `findings.md` (answers to RQ1-RQ4 with all numbers) |

## Limitations

- The global baseline is an oracle (it is told the true exposure). This makes the RQ1 test conservative;
  a realistic auto-exposure that estimates the light level could favour local adaptation.
- The three retina parameters were tuned on dark Fashion-MNIST validation images (global normalization has
  nothing to tune), then frozen for all datasets.
- Grayscale CIFAR-10 with small networks gives low absolute accuracy (47-70 % clean); CIFAR-10 has no P2 or P7.
- Energy figures are estimates from 45 nm per-operation costs; they ignore membrane updates, memory access
  and data movement and depend on T = 25 time steps. They are not hardware measurements.
- Confidence intervals come from resampling test images with the 3 seeds averaged; they show how precisely
  a seed-averaged difference is measured on this test set, not the variation between training runs.
- Grad-CAM on the 4 x 4 last convolutional block is coarse and sometimes all zero, so RQ4 stays open.
- All models are trained on clean images only (no training with dark images).

## License

MIT, see `LICENSE`.

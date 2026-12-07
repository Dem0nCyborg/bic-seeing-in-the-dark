# Seeing in the Dark

**Does the retina's light adaptation make spiking vision robust in low light?**

Course project for 525 Brain-Inspired Computing, Rutgers (Fall 2026).
Team: Chandan Bhopi, Rithvika Sapalya, Pranjali Chavan, Riya Bankar.

We build spiking neural networks (SNNs) whose input stage copies two retinal tricks,
local light adaptation and ON/OFF centre-surround filtering, test them on images made
dark with a realistic photon-noise model, and compare them with standard spike encodings
and a conventional CNN, in accuracy, spikes and estimated energy.

> **Status:** Phase 6 (explainability: Grad-CAM, attribution precision, deletion curves; all training runs done in Phases 4-5). Final analysis, figures and the live demo
> are added in later phases. This README is a stub and is completed in Phase 10.

## Setup

Python 3.12 is required (3.13 also works).

```bash
# conda (Mac, iLab, Amarel)
conda create -n bic python=3.12 -y
conda activate bic
pip install -r requirements.txt

# or a plain venv
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# GPU clusters (iLab, Amarel): install the CUDA 12.9 build of PyTorch first
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt

python scripts/check_env.py       # versions, GPU, tiny snnTorch forward pass
```

Download the datasets once (about 230 MB, into `data/`, which git ignores):

```bash
python -c "from src.data import download_all; download_all()"
```

## Tests

```bash
pytest -m "not data"     # fast CPU tests (what CI runs)
pytest                   # everything, including dataset and checksum tests
python scripts/make_checksums.py   # verify low-light noise matches the committed checksums
```

## Train and evaluate

```bash
python -m src.train    --dataset mnist --pipeline P1 --seed 0 [--resume]   # -> runs/mnist_P1_s0/
python -m src.evaluate --run runs/mnist_P1_s0                              # -> eval.csv, preds.npz
python scripts/check_phase2_gate.py                                        # Phase 2 Exit Gate
python scripts/check_phase3_gate.py                                        # Phase 3 Exit Gate
python scripts/time_epoch.py --pipelines P1 P5                             # epoch timing on this machine
```

Slurm (submit from the repo root; re-submitting resumes or skips a finished run):

```bash
sbatch --job-name=mnist_P1_s0 scripts/slurm/ilab_run.sh   mnist P1 0    # iLab
sbatch --job-name=mnist_P1_s0 scripts/slurm/amarel_run.sh mnist P1 0    # Amarel
```

Sweep (plan §3.4): builds the run list, skips runs that are already trained and evaluated, and runs
the rest here or as one Slurm job array (each task trains with `--resume`, then evaluates). It refuses
to start if tracked files have uncommitted changes, so every run records the same commit.

```bash
python scripts/sweep.py --datasets mnist fmnist --pipelines P1 P2 P3 P4 P5 P6 P7 --seeds 0 1 2 --slurm   # Amarel
python scripts/sweep.py ... --slurm --cluster ilab        # iLab
python scripts/sweep.py ... --resume                      # here, one run after another
python scripts/collect_results.py                         # -> results/metrics_all.csv (prints expected vs actual rows)
python scripts/check_phase4_gate.py                       # Phase 4 Exit Gate + results/figures/quicklook_phase4.png
python scripts/sweep.py --datasets cifar10g --pipelines P1 P3 P4 P5 P6 --seeds 0 1 2 --slurm   # CIFAR (compressed track)
python scripts/check_phase5_gate.py                       # Phase 5 Exit Gate + results/figures/quicklook_phase5.png
```

Rate-coded evaluation draws its spikes from a CPU `torch.Generator` (seed 7), so `eval.csv`
for a given model is identical on CPU and GPU. Training spikes use the device RNG.

## Retina front end

`src/retina.py`: DoG ON/OFF centre-surround filtering and local light adaptation (reflect padding,
kernel size `2*ceil(3*sigma)+1`, fixed per-dataset gains). The parameters were tuned once on
Fashion-MNIST validation data and are **frozen** in `configs/retina.yaml` (all 9 tuning results in
`results/tuning_retina.csv`). They must not change after Phase 3.

```bash
python scripts/tune_retina.py     # tuning + gains + freeze (refuses to run once retina.yaml is FROZEN)
```

## Explainability (Phase 6)

`src/xai.py`: Grad-CAM for SNN and CNN on the output of the last conv block (true-class membrane
summed over time for the SNN, logit for the CNN); `gradcam(model, model_type, x_input, target_class)`
works on a single image. Seed-0 models, native normalization, sigma_read 0, CPU.

```bash
python scripts/run_xai.py images      # configs/xai_images.yaml: 16 stratified test images per dataset (seed 123)
python scripts/run_xai.py precision   # results/xai_precision.csv: MNIST, F-MNIST, 1,000 images, 8 levels
python scripts/run_xai.py deletion    # results/deletion.csv: all datasets, 500 images, levels clean and 3
python scripts/run_xai.py cams        # results/xai_cams.npz: maps of the XAI images (for Fig 6)
python scripts/fig_xai.py             # Fig 6 from the committed files above
python scripts/check_phase6_gate.py   # Phase 6 Exit Gate
```

## Figures

```bash
python scripts/fig_lowlight.py    # Fig 1: example images at every light level (+ local adaptation row)
python scripts/fig_retina.py      # Fig 2: input, ON, OFF, adapted, adapted + ON/OFF at 1000 vs 3 photons
python scripts/fig_xai.py         # Fig 6: Grad-CAM grids (pipelines x light levels) per dataset
```

## Repository map

| Path | Contents |
|---|---|
| `src/` | library code (`data`, `lowlight`, `retina`, `encoding`, `models`, `train`, `evaluate`, `xai`, `analysis`, `inference`) |
| `configs/` | `base.yaml`, per-dataset and per-pipeline configs, `retina.yaml`, validation split indices |
| `scripts/` | environment check, checksums, figures, sweeps and Slurm jobs |
| `tests/` | pytest suite; `@pytest.mark.data` tests need the dataset downloads |
| `runs/` | one folder per training run (committed; small models) |
| `results/` | metrics CSVs and figures |
| `demo/` | live demo app (Phase 8) |
| `report/` | report and slides material |

## License

MIT, see `LICENSE`.

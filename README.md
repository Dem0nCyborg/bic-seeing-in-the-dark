# Seeing in the Dark

**Does the retina's light adaptation make spiking vision robust in low light?**

Course project for 525 Brain-Inspired Computing, Rutgers (Fall 2026).
Team: Chandan Bhopi, Rithvika Sapalya, Pranjali Chavan, Riya Bankar.

We build spiking neural networks (SNNs) whose input stage copies two retinal tricks,
local light adaptation and ON/OFF centre-surround filtering, test them on images made
dark with a realistic photon-noise model, and compare them with standard spike encodings
and a conventional CNN, in accuracy, spikes and estimated energy.

> **Status:** Phase 1 (foundation) in progress. Results, figures and the live demo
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

## Figures

```bash
python scripts/fig_lowlight.py    # Fig 1: example images at every light level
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

#!/bin/bash -l
#SBATCH --job-name=bic-run
#SBATCH -G 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
#
# iLab: train + evaluate one run (plan §3.4 CLI). Submit from the repo root:
#   sbatch --job-name=mnist_P1_s0 scripts/slurm/ilab_run.sh mnist P1 0
# Re-submitting the same command resumes an interrupted run (--resume) and skips a
# completed one. Download the dataset on the login node first (compute nodes may be offline).
set -euo pipefail

DATASET=${1:?usage: ilab_run.sh DATASET PIPELINE SEED}
PIPELINE=${2:?usage: ilab_run.sh DATASET PIPELINE SEED}
SEED=${3:?usage: ilab_run.sh DATASET PIPELINE SEED}
RUN_ID="${DATASET}_${PIPELINE}_s${SEED}"

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== ${RUN_ID} on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
git log -1 --format="commit %H" || true

python -m src.train --dataset "${DATASET}" --pipeline "${PIPELINE}" --seed "${SEED}" --resume
python -m src.evaluate --run "runs/${RUN_ID}"
echo "=== done ${RUN_ID} at $(date) ==="

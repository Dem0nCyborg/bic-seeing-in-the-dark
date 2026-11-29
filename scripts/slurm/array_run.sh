#!/bin/bash
#SBATCH --job-name=bic-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%A_%a.out
#
# One task of a sweep job array: train + evaluate the run on line (SLURM_ARRAY_TASK_ID + 1) of
# RUNLIST ("DATASET PIPELINE SEED" per line). Submitted by scripts/sweep.py --slurm, which adds
# the cluster's GPU flags (Amarel: --partition=gpu --gres=gpu:1 --constraint=ampere|adalovelace,
# because V100 nodes cannot run the pinned CUDA 12.9 PyTorch build; iLab: -G 1).
# A requeued or re-submitted task resumes from last.pt; a completed run is skipped by train.
set -euo pipefail

RUNLIST=${1:?usage: array_run.sh RUNLIST}
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${RUNLIST}")
read -r DATASET PIPELINE SEED <<< "${LINE}"
if [ -z "${SEED:-}" ]; then
  echo "no run on line $((SLURM_ARRAY_TASK_ID + 1)) of ${RUNLIST}" >&2
  exit 1
fi
RUN_ID="${DATASET}_${PIPELINE}_s${SEED}"

source .venv/bin/activate
export PYTHONUNBUFFERED=1

echo "=== ${RUN_ID} (array task ${SLURM_ARRAY_TASK_ID}) on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

python -m src.train --dataset "${DATASET}" --pipeline "${PIPELINE}" --seed "${SEED}" --resume
python -m src.evaluate --run "runs/${RUN_ID}"
echo "=== done ${RUN_ID} at $(date) ==="

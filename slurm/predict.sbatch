#!/bin/bash
#SBATCH --job-name=qwen-predict
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --account=<course_or_lab_account>
##SBATCH --partition=<gpu_partition>
#
# Usage (from repo root):
#   sbatch slurm/predict.sbatch                                   # frozen base, default template
#   ADAPTER=checkpoints/run1/final TEMPLATE=v1_oneshot sbatch slurm/predict.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/activate.sh

TEMPLATE="${TEMPLATE:-v1_zeroshot}"
TAG="${TAG:-$(date +%m%d_%H%M)}"
ARGS=(--split test --template "$TEMPLATE" --batch-size 32 --out "outputs/submissions/sub_${TAG}.csv")
if [ -n "${ADAPTER:-}" ]; then ARGS+=(--adapter "$ADAPTER"); fi
python scripts/predict.py "${ARGS[@]}"

#!/bin/bash
#SBATCH --job-name=qwen-eval-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
## If your cluster/course needs it, uncomment and fill in:
##SBATCH --account=<course_or_lab_account>
##SBATCH --partition=<gpu_partition>
#
# Frozen-base validation baseline, both prompt templates, so we see whether
# a fixed one-shot example alone fixes formatting before we touch RL.
# Submit from the repo root:  mkdir -p logs && sbatch slurm/eval_base.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/activate.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

for T in v1_zeroshot v1_oneshot; do
  python scripts/evaluate.py --split validation --template "$T" --batch-size 32
done

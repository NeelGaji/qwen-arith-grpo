#!/bin/bash
#SBATCH --job-name=qwen-eval-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
## Account: pass `sbatch --account=<acct> ...` or `export SBATCH_ACCOUNT=<acct>` (see README).
##SBATCH --account=<course_or_lab_account>
##SBATCH --partition=<gpu_partition>
#
# Frozen-base validation baseline: every prompt template on all 300 validation questions,
# model loaded once, comparison table at the end of the log and in
# outputs/compare_validation.txt.
# Submit from the repo root:   mkdir -p logs && sbatch slurm/eval_base.sbatch
# Subset of templates:         TEMPLATES=v1_zeroshot,v2_steps_fewshot sbatch slurm/eval_base.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/activate.sh
nvidia-smi --query-gpu=name,memory.total --format=csv

python scripts/evaluate.py --split validation --templates "${TEMPLATES:-all}" --batch-size 32

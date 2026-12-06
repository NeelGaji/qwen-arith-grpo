#!/bin/bash
#SBATCH --job-name=qwen-grpo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
## Account: `export SBATCH_ACCOUNT=<acct>` in ~/.bashrc, or `sbatch --account=<acct> ...`
#
# GRPO + LoRA. Resumable: the job requeues itself 3 min before the time limit, and on
# restart train_grpo.py picks up the last checkpoint in RUN_DIR. Resubmitting the same
# command after a crash/preemption also resumes.
#
#   sbatch slurm/train_grpo.sbatch                                     # defaults
#   RUN=grpo_v2steps TEMPLATE=v2_steps_fewshot sbatch slurm/train_grpo.sbatch
#   RUN=grpo_hard EXTRA="--difficulties hard" sbatch slurm/train_grpo.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/hpc/activate.sh

RUN="${RUN:-grpo_v1oneshot_r8qv}"
TEMPLATE="${TEMPLATE:-v1_oneshot}"
RUN_DIR="checkpoints/$RUN"
mkdir -p "$RUN_DIR" logs
echo "== job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) run=$RUN template=$TEMPLATE host=$(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

requeue() {
  echo "== time limit near: requeueing $SLURM_JOB_ID at $(date)"
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
}
trap requeue USR1

# Run in the background so the USR1 trap can fire while Python is busy.
python scripts/train_grpo.py --output-dir "$RUN_DIR" --template "$TEMPLATE" ${EXTRA:-} &
wait $!
status=$?
echo "== python exited with $status at $(date)"
exit $status

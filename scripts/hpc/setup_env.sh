#!/bin/bash
# One-time env setup on NYU HPC. Run on a GPU node so the CUDA check is meaningful:
#   srun --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
#   bash scripts/hpc/setup_env.sh
# Puts everything on /scratch (home quota is tiny). Override with ENV_DIR=... if you want.
set -euo pipefail

SCRATCH_DIR="${SCRATCH:-/scratch/$USER}"
ENV_DIR="${ENV_DIR:-$SCRATCH_DIR/envs/qwen-arith}"
CONDA_DIR="${CONDA_DIR:-$SCRATCH_DIR/miniforge3}"
TORCH_INDEX="${TORCH_INDEX:-}"   # e.g. https://download.pytorch.org/whl/cu126 if the default wheel needs a newer driver

if [ ! -x "$CONDA_DIR/bin/conda" ]; then
  echo ">> installing miniforge into $CONDA_DIR"
  curl -fsSL -o /tmp/miniforge.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

if [ ! -d "$ENV_DIR" ]; then
  conda create -y -p "$ENV_DIR" python=3.11
fi
conda activate "$ENV_DIR"

if [ -n "$TORCH_INDEX" ]; then
  pip install torch --index-url "$TORCH_INDEX"
else
  pip install torch
fi
pip install -r requirements.txt

nvidia-smi --query-gpu=name,driver_version --format=csv || true
python - <<'PY'
import torch, transformers, peft, trl
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| cuda available:", torch.cuda.is_available())
print("transformers", transformers.__version__, "peft", peft.__version__, "trl", trl.__version__)
if not torch.cuda.is_available():
    print("!! CUDA not available. Either you're not on a GPU node, or the torch wheel needs a newer driver.")
    print("!! Fix: TORCH_INDEX=https://download.pytorch.org/whl/cu126 bash scripts/hpc/setup_env.sh")
PY
echo ">> env ready: source $CONDA_DIR/etc/profile.d/conda.sh && conda activate $ENV_DIR"

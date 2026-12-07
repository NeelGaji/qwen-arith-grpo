# Source this (don't execute): source scripts/hpc/activate.sh
SCRATCH_DIR="${SCRATCH:-/scratch/$USER}"
source "${CONDA_DIR:-$SCRATCH_DIR/miniforge3}/etc/profile.d/conda.sh"
conda activate "${ENV_DIR:-$SCRATCH_DIR/envs/qwen-arith}"
export HF_HOME="${HF_HOME:-$SCRATCH_DIR/hf_cache}"   # keep model downloads off /home
export TOKENIZERS_PARALLELISM=false

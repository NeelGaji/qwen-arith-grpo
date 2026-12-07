#!/bin/bash
# Run GRPO in the background inside an interactive GPU session (e.g. OnDemand Jupyter),
# surviving terminal disconnects. Re-running the SAME line resumes from the last checkpoint
# (also after the OnDemand session itself ends and you land on a new node).
#
#   bash scripts/hpc/train_bg.sh <run_name> [train_grpo.py args...]
#   bash scripts/hpc/train_bg.sh grpo_v1os_hardguard --difficulties hard --guard-n 150
#   tail -f logs/<run_name>.log
#   SCRIPT=train_sft bash scripts/hpc/train_bg.sh sft_pp --trace pp --template t2_pp   # SFT stage
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN="$1"; shift
source scripts/hpc/activate.sh
mkdir -p logs "checkpoints/$RUN"
if pgrep -f "checkpoints/$RUN( |$)" >/dev/null; then
  echo "already running for $RUN:"; pgrep -af "checkpoints/$RUN( |$)"; exit 1
fi
echo "== start $(date) host=$(hostname) args: $*" >> "logs/$RUN.log"
nohup python "scripts/${SCRIPT:-train_grpo}.py" --output-dir "checkpoints/$RUN" "$@" >> "logs/$RUN.log" 2>&1 &
echo "started pid $! -> logs/$RUN.log"

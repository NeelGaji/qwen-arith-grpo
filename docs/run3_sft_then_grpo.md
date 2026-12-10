# Run 3: trace SFT, then GRPO from the SFT adapter

## What the 0.933 submission is (branch `accuracy-93.333`)
- LoRA r2 on q,k,v,o,gate,up + r1 on down = 961,536 params.
- SFT: 1,800 train rows, target = digit/carry trace (`t1_digit` prompt), lr 3e-4, 30 epochs, best = epoch 4 (val 0.937, hard 0.82). Later epochs got worse (0.917-0.927).
- GRPO from that adapter: 8 gens, temp 1.0, beta 0, lr 5e-6, starter reward, failed train rows x3, 600 steps. Val 0.937 -> 0.940 (+1 question). Only 11.5% of groups had any reward variance, so GRPO had almost nothing to learn from.
- All 18 val misses are hard `a * b - c`, and every one is a slip inside the 2-digit x 2-digit digit trace (the middle column packs a1*b0 + a0*b1 + carry into one pair). The subtraction steps were right.
- Same val as our GRPO run 1 (0.937, hard 0.82). The digit trace is not ahead of us; it is a different route to the same ceiling.

## Hypothesis
The format is the bottleneck, not params or RL. `pp` traces split 2x2 multiplication into 2x1 products (val medium is already 99-100%) and one addition, and each line is checkable by `step_check` reward.

## Steps (A100, OnDemand terminal)
```bash
cd /scratch/$USER/qwen-arith-grpo && git fetch origin && git checkout claude/project-thread-gt9644 && git pull
source scripts/hpc/activate.sh
python -m pytest -q tests
# 0. smoke (1 min)
python scripts/train_sft.py --output-dir checkpoints/smoke_sft --smoke
# 1. A/B on the SAME recipe, only the trace changes (~10 min each on A100)
SCRIPT=train_sft bash scripts/hpc/train_bg.sh sft_digit --trace digit --template t1_digit
SCRIPT=train_sft bash scripts/hpc/train_bg.sh sft_pp    --trace pp    --template t2_pp
tail -f logs/sft_pp.log            # [val] lines once per epoch
cat checkpoints/sft_*/val_history.jsonl
# 2. GRPO from the winner, hard-focused, 8 generations, step-check reward
bash scripts/hpc/train_bg.sh grpo_from_sft_pp --init-adapter checkpoints/sft_pp/best \
  --difficulties hard --guard-n 150 --num-generations 8 --prompts-per-step 8 \
  --reward step_check --beta 0 --lr 5e-6 --epochs 3 --eval-every 20 --save-every 20
# 2b. if most groups are saturated (frac_reward_zero_std > ~0.7 in the log), add fresh hard prompts:
#     ... same line ... --synthetic 1500
# 3. paired comparison and submission
python scripts/evaluate.py --adapter checkpoints/sft_digit/best --run-name sft_digit_val
python scripts/evaluate.py --adapter checkpoints/sft_pp/best    --run-name sft_pp_val
python scripts/compare_runs.py outputs/sft_digit_val outputs/sft_pp_val
python scripts/predict.py --adapter checkpoints/<run>/<ckpt> --out submissions/<run>.csv
```
`sft_digit` should land near 0.937; if it does not, our port differs from theirs and the A/B is void.

# qwen-arith-grpo

NYU Tandon DL F26 Project 2: improve **Qwen2.5-0.5B-Instruct** on integer arithmetic with
**LoRA (≤1M trainable params) + GRPO**. Kaggle closes Dec 13 2026 11:59 PM ET; report due Dec 15.

Hard rules baked into the code (don't change these without re-reading the Rules tab):
greedy decoding, one completion per question, `max_new_tokens=128`, a fixed named prompt
template (`src/arith/prompts.py`), and one fixed parser (`parse_final` in `src/arith/parsing.py`:
integer on the last line starting with `FINAL:`). No difficulty/id in the prompt.

## Layout
```
src/arith/prompts.py    fixed prompt templates (v1_*: answer-only style; v2_*: forced step-by-step working)
src/arith/parsing.py    the answer parser + miss diagnostics
src/arith/generate.py   model/adapter loading + batched greedy generation
scripts/evaluate.py     labelled split -> metrics.json, summary.txt, predictions.jsonl
scripts/predict.py      test split -> Kaggle CSV (+ raw completions). The exact inference script.
scripts/analyze_misses.py  which arithmetic step fails on wrong answers (diagnostics only)
scripts/train_grpo.py   GRPO + LoRA (TRL), resumable, periodic greedy val eval
scripts/compare_runs.py    paired base-vs-adapter comparison (fixed/broken, McNemar p)
scripts/plot_training.py   reward / KL / length / val-accuracy curves for the report
src/arith/rewards.py    reward functions (use the same parser as inference)
scripts/hpc/            env setup + activate for NYU HPC
slurm/                  sbatch jobs
tests/                  parser unit tests
data/                   Kaggle CSVs go here (gitignored, repo is public)
```

## Step 1 on NYU HPC: frozen-base baseline

```bash
# login node
cd /scratch/$USER
git clone https://github.com/NeelGaji/qwen-arith-grpo.git && cd qwen-arith-grpo
# copy the 4 Kaggle CSVs into data/  (scp from laptop, or kaggle CLI)

# one-time env (on a GPU node so the CUDA check is real)
srun --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash
bash scripts/hpc/setup_env.sh
source scripts/hpc/activate.sh
pytest -q tests                                                     # parser tests
python scripts/evaluate.py --limit 12 --batch-size 4 --run-name smoke   # 1-min smoke test, read the completions
exit

# full baseline: every template on all 300 validation questions, one job, model loaded once
mkdir -p logs && sbatch slurm/eval_base.sbatch
squeue -u $USER                       # wait for it to finish (safe to close the terminal)
cat outputs/compare_validation.txt    # one-line-per-template comparison
# per-template tables + every completion: outputs/base_validation_<template>/
```

**SLURM account** (needed if sbatch says `please specify --account=`). Find yours with
`sacctmgr -nP show assoc user=$USER format=account`, then either pass it per job
(`sbatch --account=<acct> slurm/eval_base.sbatch`) or set it once in `~/.bashrc`:
`export SBATCH_ACCOUNT=<acct>` (sbatch reads this env var natively; no script edits needed).

**Without sbatch** (300 questions x 5 templates is a few minutes on an A100), inside an `srun` GPU shell:
`python scripts/evaluate.py --templates all` (or `--templates v1_zeroshot,v2_steps_fewshot`).

Run long things with `sbatch`, not in an OnDemand/Jupyter terminal: the job survives a disconnect.

## Step 2: where do hard questions fail?
```bash
python scripts/analyze_misses.py outputs/base_validation_v1_oneshot outputs/base_validation_v2_steps_fewshot
```
Counts, per hard pattern (`N * N - N` vs `(N - N) * N`), which written step is wrong first
(multiplication / subtraction / chain / answer-only), with example completions. CPU, seconds.

## Step 3: GRPO training
```bash
export SBATCH_ACCOUNT=<acct>                      # once, or put it in ~/.bashrc
sbatch slurm/train_grpo.sbatch                    # starter config, template v1_oneshot
RUN=grpo_v2steps TEMPLATE=v2_steps_fewshot sbatch slurm/train_grpo.sbatch   # controlled variation
tail -f logs/qwen-grpo-<jobid>.out                # [val] lines = greedy val acc every 20 steps
```
- Resumes automatically: requeues itself before the time limit, and resubmitting the same
  command continues from the last `checkpoint-*` in `checkpoints/$RUN`. Don't change
  hyperparameters under an existing `RUN` name; use a new name.
- No SLURM account yet? Inside an interactive GPU session:
  `bash scripts/hpc/train_bg.sh grpo_v1os_hardguard --difficulties hard --guard-n 150 --save-every 10 --eval-every 10`
  then `tail -f logs/grpo_v1os_hardguard.log`. Re-run the same line after any disconnect to resume.
- Quick pipeline check first: `python scripts/train_grpo.py --output-dir checkpoints/smoke --smoke` (srun shell).
- Defaults = course starter (LoRA r=8 on q_proj,v_proj = 540,672 params, group 4, reward
  1/0.1/0, KL beta 0.04) except 128 completion tokens to match inference. Script refuses >1M params.
- Outputs: `val_history.jsonl` (pick the checkpoint by val), `final/` adapter,
  `param_count.json`, `train_summary.json`. Curves: `python scripts/plot_training.py checkpoints/<run>`.
- The adapter must be evaluated/submitted with the template it was trained with
  (`run_args.json`): `python scripts/evaluate.py --adapter checkpoints/<run>/checkpoint-<N> --template <t>`.

## Step 4: is the adapter really better? (paired)
```bash
python scripts/evaluate.py --adapter checkpoints/<run>/final --run-name <run>     # template auto-read from run_args.json
python scripts/compare_runs.py outputs/base_validation_v1_oneshot outputs/<run>_v1_oneshot
```
Shows questions fixed vs broken per difficulty, with an exact McNemar p-value.

Rewards (`--reward`): `starter` (1/0.1/0), `strict`, `near_miss` (wrong answers within 10%
of gold get up to +0.4), `step_check` (wrong answers get +0.4 x fraction of written steps
that are arithmetically right). Train accuracy is always logged as `rewards/exact_match/mean`.

## Making a submission
```bash
python scripts/predict.py --adapter checkpoints/<run>/final --out outputs/submissions/<run>.csv
# prints: rows=600 unique_ids=600 sentinel_-999999=0 ... (template comes from the adapter's run_args.json)
TEMPLATE=v1_zeroshot sbatch slurm/predict.sbatch                     # frozen base
ADAPTER=checkpoints/<run>/final TEMPLATE=<t> sbatch slurm/predict.sbatch   # later, with LoRA
```
Writes `outputs/submissions/sub_<tag>.csv` and `sub_<tag>_completions.jsonl`.
Record the template, adapter, and batch size you used: batched greedy decoding with left
padding can differ from batch size 1 in rare ties, so reproduce with the same batch size.

## Reading the baseline
`summary.txt` buckets every miss:
- `wrong` parsed a FINAL integer, math was wrong -> needs reasoning (GRPO's job)
- `noFINAL` finished but no FINAL line -> a format problem (prompt / SFT warm start / format reward)
- `trunc` ran out of 128 tokens -> too verbose, penalize length
- `goldInText` unparsable misses that still contain the right number -> pure format loss

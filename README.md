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

## Making a submission
```bash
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

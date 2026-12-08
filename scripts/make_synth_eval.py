"""Write a larger held-out eval set of GENERATED expressions (same shapes/ranges as train),
so two adapters can be told apart: val has only 100 hard questions (1 question = 1 point),
which cannot separate +2-3 point changes. Excludes every train/val/test expression.
SFT/GRPO --synthetic automatically skip anything in data/synth_eval_*.csv.

  python scripts/make_synth_eval.py --n 1000                     # -> data/synth_eval_hard.csv
  python scripts/evaluate.py --split synth_eval_hard --adapter checkpoints/sft_pp_syn/best --run-name pp_synth
  python scripts/compare_runs.py outputs/<run a> outputs/<run b>
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402

from arith.data import load_split  # noqa: E402
from arith.traces import _post_order, synth_expressions  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--difficulty", default="hard")
ap.add_argument("--seed", type=int, default=999)
ap.add_argument("--exclude-seeds", default="42,43",
                help="also exclude what --synthetic (<=20000) generates with these seeds: SFT uses "
                     "--seed (42), GRPO --seed+1 (43). Covers runs started before this file existed")
a = ap.parse_args()
train = load_split(a.data_dir, "train")
held = set(load_split(a.data_dir, "validation")["expression"])
if os.path.exists(os.path.join(a.data_dir, "test.csv")):
    held |= set(load_split(a.data_dir, "test")["expression"])
src = train[train["difficulty"] == a.difficulty]["expression"].tolist()
train_syn = set()
for s in filter(None, a.exclude_seeds.split(",")):
    train_syn |= set(synth_expressions(src, 20000, seed=int(s), exclude=held))
ex = synth_expressions(src, a.n, seed=a.seed, exclude=held | train_syn)
out = os.path.join(a.data_dir, f"synth_eval_{a.difficulty}.csv")
pd.DataFrame({"id": [f"synth_{i:05d}" for i in range(len(ex))], "expression": ex,
              "difficulty": a.difficulty, "answer": [_post_order(e)[1] for e in ex]}).to_csv(out, index=False)
print(f"wrote {len(ex)} rows -> {out}")

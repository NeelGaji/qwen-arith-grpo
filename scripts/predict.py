"""Exact inference script for Kaggle submission.

One greedy completion per test question, <=128 new tokens, fixed template, fixed parser.
Unparsable outputs get a sentinel answer (counted wrong by Kaggle, same as missing).
Raw completions are saved next to the CSV for the reproducibility check.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402

from arith.data import load_split  # noqa: E402
from arith.generate import load_model, generate  # noqa: E402
from arith.parsing import parse_final  # noqa: E402
from arith.prompts import DEFAULT_TEMPLATE, TEMPLATES  # noqa: E402

UNPARSABLE = -999999  # same sentinel as sample_submission; can never collide with a real answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--template", default=DEFAULT_TEMPLATE, choices=sorted(TEMPLATES))
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--out", required=True, help="submission CSV path")
    args = ap.parse_args()

    df = load_split(args.data_dir, args.split)
    tok, model = load_model(args.adapter, args.dtype)
    gens = generate(tok, model, df["expression"].tolist(), args.template, args.batch_size)

    preds = [parse_final(g["completion"]) for g in gens]
    n_bad = sum(p is None for p in preds)
    sub = pd.DataFrame({"id": df["id"], "answer": [UNPARSABLE if p is None else p for p in preds]})

    sample_path = os.path.join(args.data_dir, "sample_submission.csv")
    if args.split == "test" and os.path.exists(sample_path):
        sample = pd.read_csv(sample_path)
        assert list(sample["id"]) == list(sub["id"]), "id order/contents differ from sample_submission"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sub.to_csv(args.out, index=False)
    with open(os.path.splitext(args.out)[0] + "_completions.jsonl", "w") as f:
        for (_, r), g, p in zip(df.iterrows(), gens, preds):
            f.write(json.dumps({"id": r["id"], "expression": r["expression"], "pred": p, **g}) + "\n")
    print(f"wrote {args.out}  rows={len(sub)}  unparsable={n_bad}  "
          f"(template={args.template}, adapter={args.adapter}, batch_size={args.batch_size})")


if __name__ == "__main__":
    main()

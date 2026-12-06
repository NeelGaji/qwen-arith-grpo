"""Evaluate base model (or base + LoRA adapter) on a labelled split.

Writes to outputs/<run_name>/:
  predictions.jsonl  one row per question: prompt inputs, raw completion, parsed answer, bucket
  metrics.json       overall + per-difficulty accuracy and miss breakdown
  summary.txt        the same, human readable (also printed)
"""
import argparse
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402

from arith.data import DIFFICULTIES, load_split  # noqa: E402
from arith.generate import BASE_MODEL, load_model, generate  # noqa: E402
from arith.parsing import classify, gold_appears, is_strict_format, parse_final  # noqa: E402
from arith.prompts import DEFAULT_TEMPLATE, TEMPLATES  # noqa: E402

BUCKETS = ("correct", "wrong_math", "no_final", "truncated")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="validation", choices=["train", "validation"])
    ap.add_argument("--template", default=DEFAULT_TEMPLATE, choices=sorted(TEMPLATES))
    ap.add_argument("--adapter", default=None, help="path to LoRA adapter dir; omit for frozen base")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    run = args.run_name or f"{'base' if not args.adapter else 'lora'}_{args.split}_{args.template}"
    out = os.path.join(args.out_dir, run)
    os.makedirs(out, exist_ok=True)

    df = load_split(args.data_dir, args.split)
    if args.limit:
        df = df.head(args.limit)

    t0 = time.time()
    tok, model = load_model(args.adapter, args.dtype)
    gens = generate(tok, model, df["expression"].tolist(), args.template, args.batch_size)
    wall = time.time() - t0

    rows = []
    for (_, r), g in zip(df.iterrows(), gens):
        gold = int(r["answer"])
        text = g["completion"]
        rows.append({
            "id": r["id"], "expression": r["expression"], "difficulty": r["difficulty"],
            "gold": gold, "pred": parse_final(text),
            "bucket": classify(text, gold, g["hit_max_tokens"]),
            "strict_format": is_strict_format(text),
            "gold_in_text": gold_appears(text, gold),
            "n_new_tokens": g["n_new_tokens"], "completion": text,
        })
    with open(os.path.join(out, "predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def summarize(rs):
        n = len(rs)
        c = Counter(r["bucket"] for r in rs)
        misses_no_parse = [r for r in rs if r["bucket"] in ("no_final", "truncated")]
        return {
            "n": n,
            "accuracy": c["correct"] / n if n else 0.0,
            "buckets": {b: c[b] for b in BUCKETS},
            "parse_rate": sum(r["pred"] is not None for r in rs) / n if n else 0.0,
            "strict_format_rate": sum(r["strict_format"] for r in rs) / n if n else 0.0,
            "mean_new_tokens": sum(r["n_new_tokens"] for r in rs) / n if n else 0.0,
            # Of the unparsable misses, how many still contain the right number somewhere?
            "unparsed_but_gold_in_text": sum(r["gold_in_text"] for r in misses_no_parse),
        }

    by_diff = defaultdict(list)
    for r in rows:
        by_diff[r["difficulty"]].append(r)
    metrics = {
        "run": run, "split": args.split, "template": args.template, "adapter": args.adapter,
        "base_model": BASE_MODEL, "max_new_tokens": 128, "decoding": "greedy",
        "batch_size": args.batch_size, "dtype": str(next(model.parameters()).dtype),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "wall_seconds": round(wall, 1),
        "overall": summarize(rows),
        "per_difficulty": {d: summarize(by_diff[d]) for d in DIFFICULTIES if by_diff[d]},
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [f"run={run}  split={args.split}  template={args.template}  "
             f"gpu={metrics['gpu']}  dtype={metrics['dtype']}  wall={wall:.0f}s", ""]
    hdr = f"{'subset':<8}{'n':>5}{'acc':>8}{'correct':>9}{'wrong':>7}{'noFINAL':>9}{'trunc':>7}{'strict%':>9}{'avgTok':>8}{'goldInText*':>13}"
    lines.append(hdr)
    for name, s in [("overall", metrics["overall"])] + list(metrics["per_difficulty"].items()):
        b = s["buckets"]
        lines.append(f"{name:<8}{s['n']:>5}{s['accuracy']:>8.3f}{b['correct']:>9}{b['wrong_math']:>7}"
                     f"{b['no_final']:>9}{b['truncated']:>7}{100*s['strict_format_rate']:>8.1f}%"
                     f"{s['mean_new_tokens']:>8.1f}{s['unparsed_but_gold_in_text']:>13}")
    lines.append("")
    lines.append("* goldInText = unparsable misses (noFINAL+trunc) whose text still contains the right number.")
    lines.append(f"Per-example outputs: {os.path.join(out, 'predictions.jsonl')}")
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()

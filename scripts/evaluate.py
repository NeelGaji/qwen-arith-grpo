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
from arith.generate import BASE_MODEL, generate, load_model, resolve_template  # noqa: E402
from arith.parsing import classify, gold_appears, is_strict_format, parse_final  # noqa: E402
from arith.prompts import DEFAULT_TEMPLATE, TEMPLATES  # noqa: E402

BUCKETS = ("correct", "wrong_math", "no_final", "truncated")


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


def table(metrics):
    hdr = (f"{'subset':<8}{'n':>5}{'acc':>8}{'correct':>9}{'wrong':>7}{'noFINAL':>9}{'trunc':>7}"
           f"{'strict%':>9}{'avgTok':>8}{'goldInText*':>13}")
    lines = [hdr]
    for name, s in [("overall", metrics["overall"])] + list(metrics["per_difficulty"].items()):
        b = s["buckets"]
        lines.append(f"{name:<8}{s['n']:>5}{s['accuracy']:>8.3f}{b['correct']:>9}{b['wrong_math']:>7}"
                     f"{b['no_final']:>9}{b['truncated']:>7}{100*s['strict_format_rate']:>8.1f}%"
                     f"{s['mean_new_tokens']:>8.1f}{s['unparsed_but_gold_in_text']:>13}")
    return lines


def run_one(tok, model, df, args, template):
    tag = "base" if not args.adapter else "lora"
    run = f"{args.run_name}_{template}" if args.run_name else f"{tag}_{args.split}_{template}"
    out = os.path.join(args.out_dir, run)
    os.makedirs(out, exist_ok=True)
    print(f"\n=== {run} ===", flush=True)

    t0 = time.time()
    gens = generate(tok, model, df["expression"].tolist(), template, args.batch_size)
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

    by_diff = defaultdict(list)
    for r in rows:
        by_diff[r["difficulty"]].append(r)
    metrics = {
        "run": run, "split": args.split, "template": template, "adapter": args.adapter,
        "base_model": BASE_MODEL, "max_new_tokens": 128, "decoding": "greedy",
        "batch_size": args.batch_size, "dtype": str(next(model.parameters()).dtype),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "wall_seconds": round(wall, 1),
        "overall": summarize(rows),
        "per_difficulty": {d: summarize(by_diff[d]) for d in DIFFICULTIES if by_diff[d]},
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    lines = [f"run={run}  split={args.split}  template={template}  "
             f"gpu={metrics['gpu']}  dtype={metrics['dtype']}  wall={wall:.0f}s", ""]
    lines += table(metrics)
    lines.append("")
    lines.append("* goldInText = unparsable misses (noFINAL+trunc) whose text still contains the right number.")
    lines.append(f"Per-example outputs: {os.path.join(out, 'predictions.jsonl')}")
    txt = "\n".join(lines)
    print("\n" + txt, flush=True)
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write(txt + "\n")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="validation", help="train, validation, or synth_eval_hard (see make_synth_eval.py)")
    ap.add_argument("--template", default=None, help="single template (kept for compatibility)")
    ap.add_argument("--templates", default=None,
                    help="comma-separated templates, or 'all'. Model is loaded once; a comparison "
                         "table is written to <out-dir>/compare_<split>[_<run-name>].txt")
    ap.add_argument("--adapter", default=None, help="path to LoRA adapter dir; omit for frozen base")
    ap.add_argument("--allow-template-mismatch", action="store_true")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--limit", type=int, default=None, help="first N rows only (smoke test)")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    if args.templates == "all":
        templates = sorted(TEMPLATES)
    elif args.templates:
        templates = [t.strip() for t in args.templates.split(",") if t.strip()]
    else:
        templates = [args.template if args.allow_template_mismatch and args.template
                     else resolve_template(args.adapter, args.template, DEFAULT_TEMPLATE)]
    unknown = [t for t in templates if t not in TEMPLATES]
    if unknown:
        ap.error(f"unknown templates {unknown}; choose from {sorted(TEMPLATES)}")

    df = load_split(args.data_dir, args.split)
    if args.limit:
        df = df.head(args.limit)

    tok, model = load_model(args.adapter, args.dtype)
    results = [run_one(tok, model, df, args, t) for t in templates]

    if len(results) > 1:
        diffs = [d for d in DIFFICULTIES if d in results[0]["per_difficulty"]]
        hdr = (f"{'template':<20}{'overall':>9}" + "".join(f"{d:>9}" for d in diffs)
               + f"{'wrong':>7}{'noFINAL':>9}{'trunc':>7}{'avgTok':>8}")
        lines = [f"split={args.split}  n={len(df)}  adapter={args.adapter}", "", hdr]
        for m in sorted(results, key=lambda m: -m["overall"]["accuracy"]):
            o, b = m["overall"], m["overall"]["buckets"]
            lines.append(f"{m['template']:<20}{o['accuracy']:>9.3f}"
                         + "".join(f"{m['per_difficulty'][d]['accuracy']:>9.3f}" for d in diffs)
                         + f"{b['wrong_math']:>7}{b['no_final']:>9}{b['truncated']:>7}"
                         f"{o['mean_new_tokens']:>8.1f}")
        lines.append("")
        lines.append(f"1 question = {100/len(df):.2f} points overall, "
                     f"{100/max(1, len(df)//len(diffs)):.1f} points per difficulty column.")
        txt = "\n".join(lines)
        name = f"compare_{args.split}" + (f"_{args.run_name}" if args.run_name else "") + ".txt"
        with open(os.path.join(args.out_dir, name), "w") as f:
            f.write(txt + "\n")
        print("\n##### TEMPLATE COMPARISON #####\n" + txt)


if __name__ == "__main__":
    main()

"""Trace SFT + LoRA on the training split. Stage 1 before GRPO (scripts/train_grpo.py
--init-adapter <this run>/best).

Defaults reproduce the teammate's 0.933 recipe (branch accuracy-93.333): LoRA rank 2 on
q,k,v,o,gate,up + rank 1 on down (961,536 params), lr 3e-4 cosine, batch 8 x accum 2,
prompt tokens masked. Their best checkpoint was epoch 4 of 30 and later epochs were worse,
so the default here is 8 epochs with a greedy validation eval after every epoch.

    python scripts/train_sft.py --output-dir checkpoints/sft_pp --trace pp --template t2_pp
    python scripts/train_sft.py --output-dir checkpoints/sft_digit --trace digit --template t1_digit

Writes <out>/epoch-<k>/ adapters, <out>/val_history.jsonl and <out>/best -> best epoch
(highest val acc, ties go to the earlier epoch). Re-running the same command resumes.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,  # noqa: E402
                          TrainerCallback, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from arith import generate as gen_mod  # noqa: E402
from arith.data import DIFFICULTIES, load_split  # noqa: E402
from arith.generate import pick_dtype  # noqa: E402
from arith.parsing import parse_final  # noqa: E402
from arith.prompts import TEMPLATES, build_messages  # noqa: E402
from arith.traces import TRACES, synth_expressions  # noqa: E402

PARAM_LIMIT = 1_000_000

LORA_PRESETS = {
    # teammate's layout: 961,536 params
    "distributed": dict(r=2, lora_alpha=4, rank_pattern={"down_proj": 1}, alpha_pattern={"down_proj": 2},
                        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                        "down_proj"]),
    # course starter: 540,672 params
    "qv8": dict(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"]),
}


def _warmup(ratio):
    """transformers 5 dropped warmup_ratio; there warmup_steps takes a float < 1 as a ratio."""
    import inspect
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def lora_config(preset, dropout):
    return LoraConfig(task_type="CAUSAL_LM", lora_dropout=dropout, bias="none", **LORA_PRESETS[preset])


def val_eval(tok, model, val, template, step, out_path, bs=64):
    assert tok.padding_side == "left", "batched generation needs left padding"
    was_training = model.training
    model.eval()
    model.config.use_cache = True
    t0 = time.time()
    gens = gen_mod.generate(tok, model, val["expression"].tolist(), template, bs)
    preds = [parse_final(g["completion"]) for g in gens]
    ok = [p == a for p, a in zip(preds, val["answer"])]
    rec = {"epoch": step, "val_acc": sum(ok) / len(ok),
           "parse_rate": sum(p is not None for p in preds) / len(preds),
           "mean_new_tokens": sum(g["n_new_tokens"] for g in gens) / len(gens),
           "hit_max": sum(g["hit_max_tokens"] for g in gens),
           "eval_seconds": round(time.time() - t0, 1)}
    for d in DIFFICULTIES:
        idx = [i for i, x in enumerate(val["difficulty"]) if x == d]
        if idx:
            rec[f"val_acc_{d}"] = sum(ok[i] for i in idx) / len(idx)
    with open(out_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[val] {rec}", flush=True)
    model.config.use_cache = False
    if was_training:
        model.train()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--trace", default="pp", choices=sorted(TRACES))
    ap.add_argument("--template", default="t2_pp", choices=sorted(TEMPLATES))
    ap.add_argument("--lora", default="distributed", choices=sorted(LORA_PRESETS))
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--synthetic", type=int, default=0,
                    help="extra generated expressions (same shapes/ranges as train), added once to the SFT set")
    ap.add_argument("--synthetic-difficulty", default="hard",
                    help="comma list of difficulties whose shapes are sampled for --synthetic")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                    help="base-model dtype; auto = bf16 on A100, fp32 on T4. Use fp16 on a T4 (Colab): "
                         "fp16 base + fp32 adapters with AMP, as in the teammate's T4 run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_args.json"), "w") as f:
        json.dump({**vars(args), "stage": "sft"}, f, indent=2)  # 'template' read by predict/evaluate
    hist_path = os.path.join(args.output_dir, "val_history.jsonl")

    train = load_split(args.data_dir, "train")
    val = load_split(args.data_dir, "validation")
    trace = TRACES[args.trace]
    exprs = train["expression"].tolist()
    answers = train["answer"].astype(int).tolist()
    if args.synthetic:
        # Exclude every validation AND test expression so no held-out question is trained on.
        held = set(val["expression"])
        if os.path.exists(os.path.join(args.data_dir, "test.csv")):
            held |= set(load_split(args.data_dir, "test")["expression"])
        diffs = args.synthetic_difficulty.split(",")
        src = train[train["difficulty"].isin(diffs)]["expression"].tolist()
        syn = synth_expressions(src, args.synthetic, seed=args.seed, exclude=held)
        exprs += syn
        answers += [None] * len(syn)  # answer computed by the trace builder
        print(f"+ {len(syn)} synthetic ({diffs}), e.g. {syn[:3]}", flush=True)
    if args.smoke:
        exprs, answers, val = exprs[:32], answers[:32], val.head(12)
        args.epochs = 1

    tok = AutoTokenizer.from_pretrained(gen_mod.BASE_MODEL)
    tok.padding_side = "left"  # batched greedy val eval; training uses its own collator
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    records, max_len = [], 0
    for e, a in zip(exprs, answers):
        p = tok.apply_chat_template(build_messages(e, args.template), tokenize=True,
                                    add_generation_prompt=True)
        if isinstance(p, dict) or hasattr(p, "input_ids"):  # transformers 5 returns BatchEncoding
            p = p["input_ids"]
        c = tok(trace(e, a), add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        assert len(c) <= gen_mod.MAX_NEW_TOKENS, (e, len(c))
        max_len = max(max_len, len(c))
        records.append({"input_ids": p + c, "labels": [-100] * len(p) + c})
    print(f"sft rows: {len(records)}  longest target: {max_len} tokens", flush=True)
    print("example target:\n" + trace(exprs[-1], answers[-1]), flush=True)

    def collate(batch):
        m = max(len(r["input_ids"]) for r in batch)
        ids, lab, mask = [], [], []
        for r in batch:
            k = m - len(r["input_ids"])
            ids.append(r["input_ids"] + [tok.pad_token_id] * k)
            lab.append(r["labels"] + [-100] * k)
            mask.append([1] * len(r["input_ids"]) + [0] * k)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab),
                "attention_mask": torch.tensor(mask)}

    dtype = pick_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(gen_mod.BASE_MODEL, dtype=dtype)
    model = get_peft_model(model, lora_config(args.lora, args.lora_dropout))
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert "lora_" in n, f"non-LoRA param trainable: {n}"
            p.data = p.data.float()  # fp32 adapters, bf16 base
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_train:,} (limit {PARAM_LIMIT:,})", flush=True)
    assert n_train <= PARAM_LIMIT
    json.dump({"trainable": n_train, "lora": args.lora}, open(os.path.join(args.output_dir, "param_count.json"), "w"))
    model.config.use_cache = False
    model.enable_input_require_grads()

    out = args.output_dir

    class EpochEval(TrainerCallback):
        def on_epoch_end(self, a, state, control, model=None, **kw):
            e = round(state.epoch)
            d = os.path.join(out, f"epoch-{e}")
            model.save_pretrained(d)
            tok.save_pretrained(d)
            val_eval(tok, model, val, args.template, e, hist_path)

    bf16, fp16 = dtype == torch.bfloat16, dtype == torch.float16
    targs = TrainingArguments(
        output_dir=os.path.join(out, "trainer"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", weight_decay=0.01, **_warmup(0.05),
        bf16=bf16, fp16=fp16, logging_steps=25, save_strategy="epoch", save_total_limit=1,
        report_to="none", seed=args.seed, remove_unused_columns=False,
        use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=targs, train_dataset=Dataset.from_list(records),
                      data_collator=collate, callbacks=[EpochEval()])
    last = get_last_checkpoint(targs.output_dir) if os.path.isdir(targs.output_dir) else None
    if last:
        print(f">> resuming from {last}", flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)

    hist = {}
    for line in open(hist_path):
        r = json.loads(line)
        hist[r["epoch"]] = r  # last record per epoch wins (resumes)
    best = max(sorted(hist.values(), key=lambda r: r["epoch"]), key=lambda r: r["val_acc"])
    link = os.path.join(out, "best")
    if os.path.islink(link) or os.path.isfile(link):
        os.remove(link)
    elif os.path.isdir(link):
        import shutil
        shutil.rmtree(link)
    try:
        os.symlink(f"epoch-{best['epoch']}", link)
    except OSError:  # Google Drive has no symlinks: copy instead
        import shutil
        shutil.copytree(os.path.join(out, f"epoch-{best['epoch']}"), link)
        shutil.copy(os.path.join(out, "run_args.json"), link)
    json.dump({"best": best, "trainable_params": n_train,
               "train_seconds_this_session": round(time.time() - t0, 1),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
              open(os.path.join(out, "train_summary.json"), "w"), indent=2)
    print(f">> done. best epoch {best['epoch']}: {best}  -> {link}", flush=True)


if __name__ == "__main__":
    main()

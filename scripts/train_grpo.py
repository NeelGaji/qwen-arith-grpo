"""GRPO + LoRA on the training split (TRL). Resumable.

Defaults mirror the course starter (LoRA r=8 on q_proj,v_proj = 540,672 params, group size 4,
starter reward, small KL) except max_completion_length=128 to match inference.

Re-running the SAME command with the same --output-dir resumes from the last checkpoint
(optimizer, scheduler, RNG and adapter). Every --eval-every steps it runs the exact
inference path (greedy, 128 tokens, same template, same parser) on validation and appends
to <output-dir>/val_history.jsonl, so you can pick a checkpoint without leaking test.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from arith import generate as gen_mod  # noqa: E402
from arith.data import DIFFICULTIES, load_split  # noqa: E402
from arith.generate import pick_dtype  # noqa: E402
from arith.parsing import parse_final  # noqa: E402
from arith.prompts import TEMPLATES, build_messages  # noqa: E402
from arith.rewards import REWARDS, exact_match  # noqa: E402

PARAM_LIMIT = 1_000_000


class ValEval(TrainerCallback):
    """Greedy validation eval through the same generate() used for submissions."""

    def __init__(self, tok, val_df, template, every, out_path, batch_size):
        self.tok, self.val, self.template = tok, val_df, template
        self.every, self.out_path, self.bs = every, out_path, batch_size
        self.last = None

    def run(self, model, step):
        if self.last and self.last["step"] == step:
            return self.last
        was_training = model.training
        model.eval()
        model.config.use_cache = True
        t0 = time.time()
        gens = gen_mod.generate(self.tok, model, self.val["expression"].tolist(), self.template,
                                self.bs)
        preds = [parse_final(g["completion"]) for g in gens]
        ok = [p == a for p, a in zip(preds, self.val["answer"])]
        rec = {"step": step, "val_acc": sum(ok) / len(ok),
               "parse_rate": sum(p is not None for p in preds) / len(preds),
               "mean_new_tokens": sum(g["n_new_tokens"] for g in gens) / len(gens),
               "eval_seconds": round(time.time() - t0, 1)}
        for d in DIFFICULTIES:
            idx = [i for i, x in enumerate(self.val["difficulty"]) if x == d]
            if idx:
                rec[f"val_acc_{d}"] = sum(ok[i] for i in idx) / len(idx)
        with open(self.out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[val] {rec}", flush=True)
        if was_training:
            model.train()
        self.last = rec
        return rec

    def on_step_end(self, args, state, control, model=None, **kw):
        if self.every and state.global_step % self.every == 0:
            self.run(model, state.global_step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--template", default=None, choices=sorted(TEMPLATES),
                    help="default: the --init-adapter's template, else v1_oneshot")
    ap.add_argument("--reward", default="starter", choices=sorted(REWARDS))
    ap.add_argument("--difficulties", default="easy,medium,hard",
                    help="training-set filter (curriculum). Inference prompt never sees difficulty.")
    ap.add_argument("--guard", default="easy,medium",
                    help="difficulties to sample --guard-n extra rows from (anti-forgetting mix)")
    ap.add_argument("--guard-n", type=int, default=0,
                    help="extra rows sampled (fixed by --seed) from --guard difficulties not in --difficulties")
    # LoRA
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--target-modules", default="q_proj,v_proj")
    ap.add_argument("--lora-preset", default=None, help="'distributed' or 'qv8' (overrides --lora-r/"
                    "--lora-alpha/--target-modules); see scripts/train_sft.py")
    ap.add_argument("--init-adapter", default=None,
                    help="continue training this LoRA adapter (e.g. checkpoints/sft_pp/best) instead "
                         "of a fresh one; --template defaults to the one it was trained with")
    # GRPO
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=16, help="completions per forward pass")
    ap.add_argument("--max-completion-length", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.04, help="KL coefficient")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--save-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic", type=int, default=0,
                    help="add N generated prompts with the shapes/ranges of --difficulties train rows "
                         "(never a val/test expression); fresh hard prompts keep groups from saturating")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline")
    args = ap.parse_args()

    args.template = gen_mod.resolve_template(args.init_adapter, args.template, "v1_oneshot")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "run_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---- data: conversational prompts built from the SAME template used at inference
    diffs = [d.strip() for d in args.difficulties.split(",")]
    train = load_split(args.data_dir, "train")
    main_rows = train[train["difficulty"].isin(diffs)]
    if args.guard_n:
        pool = train[train["difficulty"].isin(args.guard.split(",")) & ~train["difficulty"].isin(diffs)]
        main_rows = pd.concat([main_rows, pool.sample(n=min(args.guard_n, len(pool)),
                                                       random_state=args.seed)])
    if args.synthetic:
        from arith.traces import _post_order, synth_expressions
        held = set(load_split(args.data_dir, "validation")["expression"])
        if os.path.exists(os.path.join(args.data_dir, "test.csv")):
            held |= set(load_split(args.data_dir, "test")["expression"])
        src = train[train["difficulty"].isin(diffs)]["expression"].tolist()
        syn = synth_expressions(src, args.synthetic, seed=args.seed + 1, exclude=held)
        main_rows = pd.concat([main_rows, pd.DataFrame({
            "id": [f"syn_{i:05d}" for i in range(len(syn))], "expression": syn,
            "difficulty": f"syn_{diffs[0]}", "answer": [_post_order(e)[1] for e in syn]})])
    train = main_rows.reset_index(drop=True)
    print(f"train rows: {len(train)}  {train['difficulty'].value_counts().to_dict()}", flush=True)
    val = load_split(args.data_dir, "validation")
    if args.smoke:
        train, val = train.head(32), val.head(12)
    ds = Dataset.from_dict({
        "prompt": [build_messages(e, args.template) for e in train["expression"]],
        "answer": train["answer"].astype(int).tolist(),
        "difficulty": train["difficulty"].tolist(),
    })

    # ---- model + LoRA
    tok = AutoTokenizer.from_pretrained(gen_mod.BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(gen_mod.BASE_MODEL, dtype=pick_dtype("auto"))
    if args.init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        print(f"init adapter: {args.init_adapter}", flush=True)
    else:
        if args.lora_preset:
            from train_sft import lora_config
            lcfg = lora_config(args.lora_preset, args.lora_dropout)
        else:
            lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                              target_modules=args.target_modules.split(","), task_type="CAUSAL_LM")
        model = get_peft_model(model, lcfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapters on a bf16 base
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen_trainable = sum(p.numel() for n, p in model.named_parameters()
                             if p.requires_grad and "lora_" not in n)
    print(f"trainable params: {n_train:,} (limit {PARAM_LIMIT:,})", flush=True)
    assert n_frozen_trainable == 0, "a non-LoRA parameter is trainable; base must stay frozen"
    assert n_train <= PARAM_LIMIT, f"{n_train:,} trainable params exceeds the 1M limit"
    with open(os.path.join(args.output_dir, "param_count.json"), "w") as f:
        json.dump({"trainable": n_train, "init_adapter": args.init_adapter,
                   "lora_preset": args.lora_preset, "r": args.lora_r, "alpha": args.lora_alpha,
                   "target_modules": args.target_modules}, f, indent=2)

    # ---- GRPO config. per_device_train_batch_size counts COMPLETIONS.
    completions_per_step = args.prompts_per_step * args.num_generations
    assert completions_per_step % args.micro_batch == 0
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cfg = GRPOConfig(
        output_dir=args.output_dir,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.micro_batch,
        reward_weights=[1.0, 0.0],  # second func = exact_match, logged only
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        num_train_epochs=args.epochs,
        max_steps=4 if args.smoke else args.max_steps,
        logging_steps=1,
        save_strategy="steps",
        save_steps=2 if args.smoke else args.save_every,
        save_total_limit=None,  # keep all: tiny adapters, and we pick by val
        bf16=bf16,
        seed=args.seed,
        report_to="none",
        log_completions=True,
        num_completions_to_print=2,
    )
    val_cb = ValEval(tok, val, args.template, 2 if args.smoke else args.eval_every,
                     os.path.join(args.output_dir, "val_history.jsonl"), batch_size=64)
    trainer = GRPOTrainer(model=model, reward_funcs=[REWARDS[args.reward], exact_match], args=cfg,
                          train_dataset=ds, processing_class=tok, callbacks=[val_cb])

    last = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    if last:
        print(f">> resuming from {last}", flush=True)
    else:
        val_cb.run(trainer.model, 0)  # step-0 = frozen base with this template
    t0 = time.time()
    trainer.train(resume_from_checkpoint=last)
    final = os.path.join(args.output_dir, "final")
    trainer.model.save_pretrained(final)
    tok.save_pretrained(final)
    rec = val_cb.run(trainer.model, trainer.state.global_step)
    with open(os.path.join(args.output_dir, "train_summary.json"), "w") as f:
        json.dump({"final_val": rec, "trainable_params": n_train,
                   "train_seconds_this_session": round(time.time() - t0, 1),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
                  f, indent=2)
    print(f">> done. adapter: {final}", flush=True)


if __name__ == "__main__":
    main()

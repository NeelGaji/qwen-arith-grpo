"""Model loading and greedy batched generation shared by eval and submission."""
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import build_prompt

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128  # competition limit; do not raise


def pick_dtype(name: str):
    if name == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32  # fp16 can overflow on Qwen; fp32 is safe for 0.5B
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def load_model(adapter: str | None = None, dtype: str = "auto", device: str | None = None):
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"  # lets you smoke-test on a Mac
        else:
            device = "cpu"
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"  # required for batched decoder-only generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=pick_dtype(dtype))
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()  # inference only; numerically same as unmerged up to fp error
    model.to(device).eval()
    return tok, model


@torch.inference_mode()
def generate(tok, model, expressions, template: str, batch_size: int = 32,
             max_new_tokens: int = MAX_NEW_TOKENS):
    """Greedy decoding. Returns list of dicts: completion, n_new_tokens, hit_max_tokens."""
    assert max_new_tokens <= MAX_NEW_TOKENS, "competition caps new tokens at 128"
    out = []
    t0 = time.time()
    for i in range(0, len(expressions), batch_size):
        chunk = expressions[i : i + batch_size]
        prompts = [build_prompt(tok, e, template) for e in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1] :]
        for row in new:
            ids = row.tolist()
            # count real tokens (stop at first eos/pad)
            n = len(ids)
            for j, t in enumerate(ids):
                if t in (tok.eos_token_id, tok.pad_token_id):
                    n = j
                    break
            text = tok.decode(ids[:n], skip_special_tokens=True)
            out.append({"completion": text, "n_new_tokens": n,
                        "hit_max_tokens": n >= max_new_tokens})
        print(f"  generated {min(i + batch_size, len(expressions))}/{len(expressions)} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return out


def adapter_template(adapter: str | None):
    """Template an adapter was trained with, from run_args.json next to it (or None)."""
    import json
    import os

    if not adapter:
        return None
    for d in (adapter, os.path.dirname(os.path.normpath(adapter))):
        p = os.path.join(d, "run_args.json")
        if os.path.exists(p):
            return json.load(open(p)).get("template")
    return None


def resolve_template(adapter: str | None, requested: str | None, default: str) -> str:
    """Use the adapter's training template unless told otherwise; refuse a silent mismatch."""
    trained = adapter_template(adapter)
    if requested and trained and requested != trained:
        raise SystemExit(f"adapter was trained with template {trained!r} but --template {requested!r} "
                         f"was given. Pass --allow-template-mismatch if this is intentional.")
    return requested or trained or default

"""Training curves for the report: reward, no-signal groups, KL, length, validation accuracy.

  python scripts/plot_training.py checkpoints/grpo_v1_oneshot [more run dirs to overlay]
Writes <first run dir>/training_curves.png
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run):
    ckpts = sorted(glob.glob(os.path.join(run, "checkpoint-*")),
                   key=lambda p: int(p.rsplit("-", 1)[1]))
    logs = json.load(open(os.path.join(ckpts[-1], "trainer_state.json")))["log_history"] if ckpts else []
    logs = [l for l in logs if "reward" in l]
    val = []
    vp = os.path.join(run, "val_history.jsonl")
    if os.path.exists(vp):
        seen = {}
        for line in open(vp):
            r = json.loads(line)
            seen[r["step"]] = r  # resumed runs may repeat a step; keep the latest
        val = [seen[k] for k in sorted(seen)]
    return logs, val


def smooth(y, k=5):
    out = []
    for i in range(len(y)):
        w = y[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


runs = sys.argv[1:]
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
panels = [("rewards/exact_match/mean", "train accuracy (exact match, sampled)"),
          ("frac_reward_zero_std", "fraction of groups with zero reward variance"),
          ("kl", "KL to base"),
          ("completions/mean_length", "mean completion tokens"),
          ("completions/clipped_ratio", "fraction hitting max length")]
for run in runs:
    logs, val = load(run)
    name = os.path.basename(run.rstrip("/"))
    steps = [l["step"] for l in logs]
    for a, (key, title) in zip(ax.flat, panels):
        ys = [l.get(key, float("nan")) for l in logs]
        a.plot(steps, smooth(ys), label=name)
        a.set_title(title)
        a.set_xlabel("step")
    a = ax.flat[5]
    if val:
        for key, ls in [("val_acc", "-"), ("val_acc_hard", "--")]:
            a.plot([v["step"] for v in val], [v.get(key) for v in val], ls, marker="o",
                   label=f"{name} {key}")
    a.set_title("validation accuracy (greedy, exact inference path)")
    a.set_xlabel("step")
for a in ax.flat:
    a.grid(alpha=0.3)
ax.flat[0].legend(fontsize=8)
ax.flat[5].legend(fontsize=7)
fig.tight_layout()
out = os.path.join(runs[0], "training_curves.png")
fig.savefig(out, dpi=120)
print("wrote", out)

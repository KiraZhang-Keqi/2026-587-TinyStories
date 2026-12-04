"""Make the final plot, results table and story samples.

Usage:
    python report.py out/m1 out/m5 out/m20 out/m90 [out/m20_wide out/m20_deep]
Reads out/<run>/log.jsonl, eval.json, stories.jsonl, judge/summary_*.json and
results/llama2c_bpb.json (whichever exist). Writes to results/:
    loss_curves.png   val loss vs training time and vs tokens seen, all models
    results.md        the results table
    stories.md        two stories per model from the same prompt
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# one blue ramp, light -> dark = small -> large (model size is ordered);
# extra runs (wide/deep variants) use orange
SIZE_COLORS = ["#6aabf1", "#257de0", "#1b64be", "#0e3d7e", "#0a2c5c"]
EXTRA_COLORS = ["#f47230", "#c4561c", "#8f3c10"]
DIMS = ["grammar", "consistency", "creativity", "coherent"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_run(run):
    name = os.path.basename(os.path.normpath(run))
    log = read_jsonl(os.path.join(run, "log.jsonl"))
    meta = next(r for r in log if r["type"] == "meta")
    evals = [r for r in log if r["type"] == "eval"]
    final = next((r for r in log if r["type"] == "final"), None)
    ev = None
    if os.path.exists(os.path.join(run, "eval.json")):
        with open(os.path.join(run, "eval.json")) as f:
            ev = json.load(f)
    stories = read_jsonl(os.path.join(run, "stories.jsonl")) if os.path.exists(
        os.path.join(run, "stories.jsonl")) else []
    return {"name": name, "meta": meta, "evals": evals, "final": final, "eval": ev,
            "stories": stories}


def fmt_ci(s):
    if not s:
        return "-"
    lo, hi = s["ci95"]
    return f"{s['mean']:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--judge_dir", default="judge")
    ap.add_argument("--story_prompt", type=int, default=0, help="prompt id for stories.md")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [load_run(r) for r in args.runs]

    # colours: main sizes (names without '_') by size, the rest orange
    main_runs = sorted([r for r in runs if "_" not in r["name"]], key=lambda r: r["meta"]["n_params"])
    extra_runs = [r for r in runs if "_" in r["name"]]
    color = {r["name"]: SIZE_COLORS[min(i, len(SIZE_COLORS) - 1)] for i, r in enumerate(main_runs)}
    color.update({r["name"]: EXTRA_COLORS[i % len(EXTRA_COLORS)] for i, r in enumerate(extra_runs)})

    # ---------------- plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for r in main_runs + extra_runs:
        ev = [e for e in r["evals"] if e["step"] > 0]
        if not ev:
            continue
        label = f"{r['name']} ({r['meta']['n_params']/1e6:.1f}M)"
        ls = "-" if r in main_runs else "--"
        t = [e["train_time"] / 60 for e in ev]
        tok = [e["tokens"] for e in ev]
        vl = [e["val_loss"] for e in ev]
        for ax, xs in ((axes[0], t), (axes[1], tok)):
            ax.plot(xs, vl, ls, color=color[r["name"]], lw=2, label=label)
            ax.annotate(r["name"], (xs[-1], vl[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color="#444444")
    axes[0].set_xlabel("training time (minutes)")
    axes[1].set_xlabel("tokens seen")
    axes[1].set_xscale("log")
    axes[0].set_ylabel("validation loss (nats per token)")
    for ax in axes:
        ax.grid(True, color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("TinyStories: validation loss for each model size (same tokenizer, same time budget)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "loss_curves.png"), dpi=150)
    print(f"-> {args.out}/loss_curves.png")

    # ---------------- table
    judge = {}
    for p in sorted(glob.glob(os.path.join(args.judge_dir, "summary_*.json"))):
        with open(p) as f:
            judge[os.path.basename(p)[8:-5]] = json.load(f)
    lines = ["| model | layers x width | learned numbers | non-emb. | steps | tokens | "
             "val loss (nats/token) | bits per byte |"
             + "".join(f" {j}: {d} |" for j in judge for d in DIMS),
             "|---" * (8 + len(judge) * len(DIMS)) + "|"]
    for r in main_runs + extra_runs:
        c = r["meta"]["config"]
        fin = r["final"] or {}
        ev = r["eval"] or {}
        last_val = r["evals"][-1]["val_loss"] if r["evals"] else float("nan")
        vl = ev.get("val_loss", last_val)
        bpb = f"{ev['bits_per_byte']:.4f}" if ev else "-"
        row = (f"| {r['name']} | {c['n_layer']} x {c['n_embd']} | {r['meta']['n_params']/1e6:.2f}M | "
               f"{r['meta']['n_params_nonemb']/1e6:.2f}M | {fin.get('step', '-')} | "
               f"{fin.get('tokens', 0)/1e6:.0f}M | {vl:.4f} | {bpb} |")
        for j in judge:
            s = judge[j].get(r["name"], {})
            row += "".join(f" {fmt_ci(s.get(d))} |" for d in DIMS)
        lines.append(row)
    l2c_path = os.path.join(args.out, "llama2c_bpb.json")
    if os.path.exists(l2c_path):
        with open(l2c_path) as f:
            l2c = json.load(f)
        lines += ["", "llama2.c models on the same val text:", "",
                  "| model | learned numbers | vocab | val loss (nats/token) | tokens per byte | bits per byte |",
                  "|---|---|---|---|---|---|"]
        for n, d in sorted(l2c.items(), key=lambda kv: kv[1]["n_params"]):
            lines.append(f"| {n} | {d['n_params']/1e6:.2f}M | {d['vocab_size']} | {d['val_loss']:.4f} | "
                         f"{d['tokens_per_byte']:.4f} | {d['bits_per_byte']:.4f} |")
    notes = ["", "Notes: val loss and bits per byte are over the full TinyStoriesV2 val split "
             "(eval_bpb.py). Judge scores are means over the scored stories with 95% bootstrap "
             "intervals; 'coherent' is the fraction judged coherent."]
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write("\n".join(lines + notes) + "\n")
    print("\n".join(lines))
    print(f"-> {args.out}/results.md")

    # ---------------- stories
    out = ["# Two stories per model, same prompt", ""]
    for r in main_runs + extra_runs:
        st = [s for s in r["stories"] if s["prompt_id"] == args.story_prompt][:2]
        if not st:
            continue
        out.append(f"## {r['name']} ({r['meta']['n_params']/1e6:.2f}M learned numbers)\n")
        for i, s in enumerate(st, 1):
            out.append(f"**Story {i}.** _{s['prompt']}_{s['completion']}\n")
    with open(os.path.join(args.out, "stories.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"-> {args.out}/stories.md")


if __name__ == "__main__":
    main()

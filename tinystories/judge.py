"""Blind scoring of the generated stories (grammar, consistency, creativity).

Steps:
  1. python judge.py prepare out/m1 out/m5 out/m20 out/m90
       Pools every model's stories/jsonl, shuffles them, gives each an anonymous id.
       judge/blind.jsonl   - what the judge sees (no model names)
       judge/key.json      - id -> model (do not open it before scoring by hand)
       judge/human_sheet.csv - the same stories as a spreadsheet for scoring by hand
  2a. python judge.py llm              # a large model as judge (needs ANTHROPIC_API_KEY)
  2b. python judge.py human --csv judge/human_sheet_filled.csv   # or your own scores
  3. python judge.py summarize [--scores judge/llm_scores.jsonl]
       Mean score per model with 95% bootstrap intervals -> judge/summary_<name>.json

The judge prompt follows the TinyStories paper (Eldan and Li, 2023, section 3):
the judge sees the given beginning, a *** separator, and the model's continuation.
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import random

import numpy as np

JUDGE_DIR = "judge"
DIMS = ["grammar", "consistency", "creativity"]

INSTRUCTIONS = """In the following exercise, a student was given the beginning of a story and had to \
complete it into a full story. The exercise tests the student's language abilities and creativity. \
The symbol *** marks the separator between the given beginning and the student's completion.

{beginning}***{completion}

Give a short general assessment of the part written by the student (the part after ***). \
Is it grammatically correct? Is it consistent with the beginning of the story, and with itself \
(characters, objects and events stay the same, it follows the plot, it makes sense)? Pay special \
attention to whether the student completes the sentence that the *** splits in the middle. \
Is it creative? The completion may be cut off at a length limit; do not penalise that by itself.

Then grade the student's completion, each from 1 (very poor) to 10 (excellent):
- grammar
- consistency (with the beginning and with itself)
- creativity
and say whether the completion, taken as a whole, is a coherent story (true/false)."""


def cmd_prepare(args):
    pool = []
    for run in args.runs:
        with open(os.path.join(run, "stories.jsonl")) as f:
            pool.extend(json.loads(line) for line in f)
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    os.makedirs(args.out, exist_ok=True)
    key = {}
    with open(os.path.join(args.out, "blind.jsonl"), "w") as fb, \
         open(os.path.join(args.out, "human_sheet.csv"), "w", newline="") as fc:
        w = csv.writer(fc)
        w.writerow(["id", "beginning", "completion"] + DIMS + ["coherent (1/0)"])
        for i, rec in enumerate(pool):
            sid = f"s{i:04d}"
            key[sid] = {"run": rec["run"], "n_params": rec["n_params"],
                        "prompt_id": rec["prompt_id"], "sample_id": rec["sample_id"]}
            fb.write(json.dumps({"id": sid, "beginning": rec["prompt"],
                                 "completion": rec["completion"]}) + "\n")
            w.writerow([sid, rec["prompt"], rec["completion"], "", "", "", ""])
    with open(os.path.join(args.out, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    print(f"{len(pool)} stories from {len(args.runs)} models -> {args.out}/blind.jsonl, "
          f"{args.out}/human_sheet.csv (key in {args.out}/key.json)")


def cmd_llm(args):
    import anthropic
    from pydantic import BaseModel

    class Grade(BaseModel):
        assessment: str
        grammar: int
        consistency: int
        creativity: int
        coherent: bool

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise SystemExit("Set ANTHROPIC_API_KEY first:  export ANTHROPIC_API_KEY=sk-ant-...")
    client = anthropic.Anthropic(max_retries=6)
    out_path = os.path.join(args.out, args.name + "_scores.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                r = json.loads(line)
                if "error" not in r:
                    done.add(r["id"])
    with open(os.path.join(args.out, "blind.jsonl")) as f:
        todo = [json.loads(l) for l in f]
    todo = [r for r in todo if r["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(done)} already scored, scoring {len(todo)} with {args.model}")

    def score(rec):
        prompt = INSTRUCTIONS.format(beginning=rec["beginning"], completion=rec["completion"])
        try:
            resp = client.beta.messages.parse(
                model=args.model,
                max_tokens=16000,
                messages=[{"role": "user", "content": prompt}],
                output_format=Grade,
                output_config={"effort": args.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as e:
            return {"id": rec["id"], "error": f"rate limited after retries: {e}"}
        except anthropic.APIStatusError as e:
            return {"id": rec["id"], "error": f"API error {e.status_code}: {e.message}"}
        except anthropic.APIConnectionError as e:
            return {"id": rec["id"], "error": f"connection error: {e}"}
        if resp.stop_reason == "refusal" or resp.parsed_output is None:
            return {"id": rec["id"], "error": f"no grade (stop_reason={resp.stop_reason})"}
        g = resp.parsed_output
        clip = lambda v: int(min(max(v, 1), 10))
        return {"id": rec["id"], "grammar": clip(g.grammar), "consistency": clip(g.consistency),
                "creativity": clip(g.creativity), "coherent": bool(g.coherent),
                "assessment": g.assessment, "judge": resp.model}

    n_err = 0
    with open(out_path, "a") as fo, cf.ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(score, todo), 1):
            fo.write(json.dumps(res) + "\n")
            fo.flush()
            if "error" in res:
                n_err += 1
                print(f"  {res['id']}: {res['error']}")
            if i % 20 == 0:
                print(f"  {i}/{len(todo)}")
    print(f"done -> {out_path}  ({n_err} errors; run the same command again to retry them)")


def cmd_human(args):
    out_path = os.path.join(args.out, args.name + "_scores.jsonl")
    n = 0
    with open(args.csv, newline="") as fc, open(out_path, "w") as fo:
        for row in csv.DictReader(fc):
            if not row["grammar"].strip():
                continue
            rec = {"id": row["id"]}
            for d in DIMS:
                rec[d] = int(row[d])
            c = row.get("coherent (1/0)", "").strip()
            if c:
                rec["coherent"] = c in ("1", "true", "True", "yes", "y")
            fo.write(json.dumps(rec) + "\n")
            n += 1
    print(f"{n} scored stories -> {out_path}")


def bootstrap_ci(values, n_boot=10000, seed=0, alpha=0.05):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cmd_summarize(args):
    scores_path = args.scores or os.path.join(args.out, "llm_scores.jsonl")
    with open(os.path.join(args.out, "key.json")) as f:
        key = json.load(f)
    by_id = {}
    with open(scores_path) as f:
        for line in f:
            r = json.loads(line)
            if "error" not in r:
                by_id[r["id"]] = r  # later lines win
    per_model = {}
    for sid, r in by_id.items():
        k = key[sid]
        per_model.setdefault(k["run"], {"n_params": k["n_params"], "rows": []})["rows"].append(r)
    summary = {}
    for run, d in sorted(per_model.items(), key=lambda kv: kv[1]["n_params"]):
        rows = d["rows"]
        s = {"n_params": d["n_params"], "n_scored": len(rows)}
        for dim in DIMS + ["coherent"]:
            vals = [float(r[dim]) for r in rows if dim in r]
            if not vals:
                continue
            lo, hi = bootstrap_ci(vals)
            s[dim] = {"mean": float(np.mean(vals)), "ci95": [lo, hi]}
        summary[run] = s
    name = os.path.splitext(os.path.basename(scores_path))[0].replace("_scores", "")
    out_path = os.path.join(args.out, f"summary_{name}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"{'model':<12}{'params':>9}{'n':>5}  " + "".join(f"{d:>22}" for d in DIMS + ["coherent"]))
    for run, s in summary.items():
        cells = []
        for d in DIMS + ["coherent"]:
            if d in s:
                m, (lo, hi) = s[d]["mean"], s[d]["ci95"]
                cells.append(f"{m:6.2f} [{lo:5.2f},{hi:5.2f}]".rjust(22))
            else:
                cells.append("-".rjust(22))
        print(f"{run:<12}{s['n_params']/1e6:>8.2f}M{s['n_scored']:>5}  " + "".join(cells))
    print(f"-> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("runs", nargs="+"); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("llm")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="score only N stories (to try it out)")
    p.add_argument("--name", default="llm")
    p = sub.add_parser("human"); p.add_argument("--csv", required=True); p.add_argument("--name", default="human")
    p = sub.add_parser("summarize"); p.add_argument("--scores", default=None)
    for sp in sub.choices.values():
        sp.add_argument("--out", default=JUDGE_DIR)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "llm": cmd_llm, "human": cmd_human, "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()

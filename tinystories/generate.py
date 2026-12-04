"""Generate stories: every model gets the same prompts and the same random seeds.

Default: 10 prompts x 5 samples = 50 stories per model.

Usage:
    python generate.py out/m1 out/m5 out/m20 out/m90
Writes out/<run>/stories.jsonl (one story per line).
"""
import argparse
import json
import os

import torch

from common import autocast, load_meta, load_model, load_tokenizer, pick_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--samples_per_prompt", type=int, default=5)
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=0, help="0 = no top-k")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    tok = load_tokenizer(args.data_dir)
    eot = load_meta(args.data_dir)["eot_id"]
    with open(args.prompts) as f:
        prompts = json.load(f)

    for run in args.runs:
        model, ckpt = load_model(run, device)
        out_path = os.path.join(run, "stories.jsonl")
        with open(out_path, "w") as f:
            for pi, prompt in enumerate(prompts):
                ids = [eot] + tok.encode(prompt).ids  # start like a fresh story
                x = torch.tensor([ids] * args.samples_per_prompt, device=device)
                torch.manual_seed(args.seed + pi)  # same seed per prompt for every model
                with autocast(device):
                    y = model.generate(x, args.max_new_tokens, temperature=args.temperature,
                                       top_k=args.top_k or None, eos_id=eot)
                for si in range(args.samples_per_prompt):
                    new = y[si, len(ids):].tolist()
                    finished = eot in new
                    if finished:
                        new = new[:new.index(eot)]
                    rec = {"run": os.path.basename(os.path.normpath(run)),
                           "n_params": ckpt["n_params"], "prompt_id": pi, "sample_id": si,
                           "prompt": prompt, "completion": tok.decode(new),
                           "finished": finished}
                    f.write(json.dumps(rec) + "\n")
        print(f"{run}: wrote {len(prompts) * args.samples_per_prompt} stories to {out_path}")


if __name__ == "__main__":
    main()

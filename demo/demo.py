"""Live demo: the same story opening, continued by every model, one after another.

Each model gets the same prompt and the same random seed, so differences come from the
model alone. Text streams token by token, with each model's size and speed.

Usage (from the tinystories folder):
    python demo.py out/m1 out/m5 out/m20 out/m90            # interactive
    python demo.py out/m1 out/m20 --prompt "Tom had a red kite."
    python demo.py demo_ckpt/m1 demo_ckpt/m20 --device cpu     # on a laptop

At the prompt: type an opening, or a number 1-10 to use one of prompts.json,
Enter alone for a random one, "s" to change the seed, "q" to quit.
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

from common import load_meta, load_model, load_tokenizer, pick_device

BOLD, DIM, CYAN, RESET = "\033[1m", "\033[2m", "\033[36m", "\033[0m"


@torch.no_grad()
def stream(model, ids, tok, eot, max_new, temperature, top_k, device):
    """Sample one story and print it as it grows. Returns (n_tokens, seconds)."""
    x = torch.tensor([ids], device=device)
    new, printed = [], ""
    t0 = time.time()
    for _ in range(max_new):
        logits, _ = model(x[:, -model.config.block_size:])
        logits = logits[:, -1, :].float() / max(temperature, 1e-6)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        t = nxt.item()
        if t == eot:
            break
        new.append(t)
        x = torch.cat((x, nxt), dim=1)
        text = tok.decode(new)
        if not text.endswith("�"):  # wait until a multi-byte character is complete
            sys.stdout.write(text[len(printed):])
            sys.stdout.flush()
            printed = text
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return len(new), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="folders that hold ckpt.pt")
    ap.add_argument("--data_dir", default="data/tinystories", help="holds tokenizer.json and meta.json")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--prompt", default=None, help="run once with this opening, then exit")
    ap.add_argument("--max_new_tokens", type=int, default=250)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    tok = load_tokenizer(args.data_dir)
    eot = load_meta(args.data_dir)["eot_id"]
    prompts = json.load(open(args.prompts)) if os.path.exists(args.prompts) else []

    models = []
    for run in args.runs:
        model, ckpt = load_model(run, device)
        name = os.path.basename(os.path.normpath(run))
        cfg = ckpt["model_args"]
        models.append((name, model, ckpt["n_params"], f'{cfg["n_layer"]}x{cfg["n_embd"]}'))
        print(f"loaded {name}: {ckpt['n_params'] / 1e6:.2f}M params ({cfg['n_layer']} layers x {cfg['n_embd']})")
    print(f"device: {device}\n")

    seed = args.seed
    while True:
        if args.prompt is not None:
            prompt = args.prompt
        else:
            try:
                raw = input(f"{BOLD}Story opening{RESET} (1-{len(prompts)}, Enter = random, s = new seed, q = quit) > ").strip()
            except EOFError:
                break
            if raw.lower() == "q":
                break
            if raw.lower() == "s":
                seed = random.randint(0, 99999)
                print(f"seed is now {seed}\n")
                continue
            if raw.isdigit() and prompts and 1 <= int(raw) <= len(prompts):
                prompt = prompts[int(raw) - 1]
            elif raw == "" and prompts:
                prompt = random.choice(prompts)
            else:
                prompt = raw
        ids = [eot] + tok.encode(prompt).ids
        for name, model, n_params, shape in models:
            print(f"\n{CYAN}{BOLD}== {name} · {n_params / 1e6:.1f}M · {shape} =={RESET}")
            sys.stdout.write(f"{DIM}{prompt}{RESET}")
            torch.manual_seed(seed)  # same seed for every model
            n, dt = stream(model, ids, tok, eot, args.max_new_tokens, args.temperature, args.top_k, device)
            print(f"\n{DIM}[{n} tokens, {n / max(dt, 1e-9):.0f} tok/s]{RESET}")
        print()
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()

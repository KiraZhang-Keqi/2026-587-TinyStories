"""Validation loss over the WHOLE val split, in nats per token and bits per byte.

    bits per byte = (loss per token in nats) x (tokens per byte) / ln 2

Tokens per byte comes from data/tinystories/meta.json (written by prepare.py).
The val tokens are scored with overlapping windows: each window is block_size tokens
long, moves by `stride` tokens, and only its last `stride` tokens are scored, so every
token (except the very first) is scored once with at least block_size - stride tokens
of context.

Usage:
    python eval_bpb.py out/m1 out/m5 out/m20 out/m90
Writes out/<run>/eval.json.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import autocast, load_meta, load_model, pick_device


@torch.no_grad()
def eval_tokens(logits_fn, tokens, block_size, stride, batch_size, device, ctx, max_tokens=None):
    """logits_fn(x) must return logits of shape (B, T, vocab) for every position."""
    if max_tokens:
        tokens = tokens[:max_tokens]
    N = len(tokens)
    # window starts; window i covers [s, s+block_size+1) and scores targets in its last `stride`
    starts = list(range(0, max(N - block_size - 1, 0) + 1, stride))
    if starts[-1] + block_size + 1 < N:
        starts.append(N - block_size - 1)
    total_nats, total_count = 0.0, 0
    scored_upto = 0  # index (in target space) up to which targets are already scored
    for b in range(0, len(starts), batch_size):
        batch_starts = starts[b:b + batch_size]
        x = torch.stack([torch.from_numpy(tokens[s:s + block_size].astype(np.int64)) for s in batch_starts]).to(device)
        y = torch.stack([torch.from_numpy(tokens[s + 1:s + 1 + block_size].astype(np.int64)) for s in batch_starts]).to(device)
        with ctx:
            logits = logits_fn(x)
        nll = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")  # (B, T)
        for row, s in enumerate(batch_starts):
            # targets of this window are positions s .. s+block_size-1 (in target index space)
            first_new = max(scored_upto - s, 0)
            if first_new >= block_size:
                continue
            total_nats += nll[row, first_new:].sum().item()
            total_count += block_size - first_new
            scored_upto = s + block_size
    return total_nats, total_count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_tokens", type=int, default=None, help="for quick tests only")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    meta = load_meta(args.data_dir)
    tokens = np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r")
    tpb = meta["val_tokens_per_byte"]
    if args.max_tokens:
        print("WARNING: --max_tokens set; tokens-per-byte is from the full val split")
    for run in args.runs:
        model, ckpt = load_model(run, device)
        bs = model.config.block_size
        stride = min(args.stride, bs)
        nats, count = eval_tokens(lambda x: model(x)[0], tokens, bs, stride, args.batch_size, device,
                                  autocast(device), args.max_tokens)
        loss = nats / count
        bpb = loss * tpb / math.log(2)
        res = {"run": run, "n_params": ckpt["n_params"], "n_params_nonemb": ckpt["n_params_nonemb"],
               "steps": ckpt.get("step"), "tokens_seen": ckpt.get("tokens"),
               "train_time_min": (ckpt.get("train_time") or 0) / 60,
               "val_loss": loss, "val_tokens_scored": count, "tokens_per_byte": tpb,
               "bits_per_byte": bpb}
        with open(os.path.join(run, "eval.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"{run}: {ckpt['n_params']/1e6:.2f}M params | val loss {loss:.4f} nats/token | "
              f"{bpb:.4f} bits/byte")


if __name__ == "__main__":
    main()

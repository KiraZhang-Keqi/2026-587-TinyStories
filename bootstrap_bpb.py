"""Story-level bootstrap confidence intervals for bits per byte (run on the GPU VM).

Scores the val split exactly like eval_bpb.py (windows of block_size, stride 256, every
token scored once), but keeps the loss of every token, sums it per story, and then
resamples STORIES with replacement. bpb of a resample = sum(nats) / (ln 2 * sum(bytes)),
a ratio estimator, so long stories weigh more, as they do in the point estimate.
Differences between models use the SAME resampled stories (paired bootstrap).

Usage (from ~/tinystories):
    python bootstrap_bpb.py out/m1 out/m5 out/m20 out/m90 out/m20_wide out/m20_deep
Writes results/bpb_bootstrap.json and prints a table.
"""
import argparse, json, math, os

import numpy as np
import torch
import torch.nn.functional as F

from common import autocast, load_meta, load_model, pick_device


@torch.no_grad()
def per_token_nll(model, tokens, block_size, stride, batch_size, device, ctx):
    N = len(tokens)
    nll = np.full(N - 1, np.nan, dtype=np.float64)      # nll[i] = -log p(tokens[i+1] | ...)
    starts = list(range(0, max(N - block_size - 1, 0) + 1, stride))
    if starts[-1] + block_size + 1 < N:
        starts.append(N - block_size - 1)
    scored_upto = 0
    for b in range(0, len(starts), batch_size):
        bs = starts[b:b + batch_size]
        x = torch.stack([torch.from_numpy(tokens[s:s + block_size].astype(np.int64)) for s in bs]).to(device)
        y = torch.stack([torch.from_numpy(tokens[s + 1:s + 1 + block_size].astype(np.int64)) for s in bs]).to(device)
        with ctx:
            logits = model(x)[0]
        l = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none").cpu().numpy()
        for row, s in enumerate(bs):
            first = max(scored_upto - s, 0)
            if first >= block_size:
                continue
            nll[s + first:s + block_size] = l[row, first:]
            scored_upto = s + block_size
    return nll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", default="results/bpb_bootstrap.json")
    args = ap.parse_args()
    device = pick_device("auto")
    meta = load_meta(args.data_dir)
    tokens = np.array(np.memmap(os.path.join(args.data_dir, "val.bin"), dtype=np.uint16, mode="r"))
    eot = meta["eot_id"]
    # story index of every TARGET token: target i is tokens[i+1]; a story's targets end at its EOT
    story_of_target = np.cumsum(tokens[:-1] == eot)      # EOT at position i starts story +1 for targets after it
    with open(os.path.join(args.data_dir, "val_stories.json")) as f:
        stories = json.load(f)
    n_st = len(stories)
    story_bytes = np.array([len(s.encode("utf-8")) + 1 for s in stories], dtype=np.float64)
    # targets before the first EOT belong to story 0 (the stream starts with story 0's text)
    sid = np.clip(story_of_target, 0, n_st - 1)

    rng = np.random.default_rng(0)
    idx = rng.integers(0, n_st, size=(args.n_boot, n_st))
    counts = np.stack([np.bincount(r, minlength=n_st) for r in idx]).astype(np.float32)  # B x n_st
    byte_tot = counts @ story_bytes

    out, boots = {}, {}
    for run in args.runs:
        model, ckpt = load_model(run, device)
        nll = per_token_nll(model, tokens, model.config.block_size, min(args.stride, model.config.block_size),
                            args.batch_size, device, autocast(device))
        ok = ~np.isnan(nll)
        story_nats = np.bincount(sid[ok], weights=nll[ok], minlength=n_st)
        point = story_nats.sum() / story_bytes.sum() / math.log(2)
        b = (counts @ story_nats) / byte_tot / math.log(2)
        boots[run] = b
        out[run] = {"bpb": float(point), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                    "se": float(b.std())}
        print(f"{run}: bpb {point:.4f}  95% CI [{out[run]['ci95'][0]:.4f}, {out[run]['ci95'][1]:.4f}]")
        del model
    runs = list(args.runs)
    out["paired_differences"] = {}
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            d = boots[runs[i]] - boots[runs[j]]
            k = f"{os.path.basename(runs[i])}-{os.path.basename(runs[j])}"
            out["paired_differences"][k] = {"delta": float(out[runs[i]]["bpb"] - out[runs[j]]["bpb"]),
                                            "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))]}
            print(f"{k}: {out['paired_differences'][k]['delta']:+.4f}  95% CI "
                  f"[{out['paired_differences'][k]['ci95'][0]:+.4f}, {out['paired_differences'][k]['ci95'][1]:+.4f}]")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=2)
    print("->", args.out)


if __name__ == "__main__":
    main()

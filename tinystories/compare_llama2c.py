"""Evaluate Karpathy's llama2.c TinyStories models on OUR val split, in bits per byte.

This gives a fair comparison: same text, same byte count, only the tokenizer differs.
It downloads llama2.c's model.py and tokenizer files from GitHub and the checkpoints
from https://huggingface.co/karpathy/tinyllamas into third_party/llama2c/.

Usage:
    python compare_llama2c.py                       # 260K, 15M, 42M, 110M
    python compare_llama2c.py --models stories15M   # just one
Writes results/llama2c_bpb.json.

Byte convention is the same as prepare.py: UTF-8 bytes of each stripped story plus
one byte per story for the separator (here the BOS token llama2.c puts before each story).
"""
import argparse
import importlib.util
import json
import math
import os
import urllib.request

import numpy as np
import torch

from common import autocast, pick_device
from eval_bpb import eval_tokens

GH = "https://raw.githubusercontent.com/karpathy/llama2.c/master"
MODELS = {  # name: (checkpoint path on HF, tokenizer file)
    "stories260K": ("stories260K/stories260K.pt", "hf:stories260K/tok512.model"),
    "stories15M": ("stories15M.pt", "gh:tokenizer.model"),
    "stories42M": ("stories42M.pt", "gh:tokenizer.model"),
    "stories110M": ("stories110M.pt", "gh:tokenizer.model"),
}


def fetch(url, dest):
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest + ".part")
    os.replace(dest + ".part", dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--data_dir", default="data/tinystories")
    ap.add_argument("--cache", default="third_party/llama2c")
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_stories", type=int, default=None, help="for quick tests only")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = pick_device(args.device)
    hf = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/") + "/karpathy/tinyllamas/resolve/main"

    spec = importlib.util.spec_from_file_location(
        "llama2c_model", fetch(f"{GH}/model.py", os.path.join(args.cache, "model.py")))
    l2c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(l2c)
    from sentencepiece import SentencePieceProcessor

    with open(os.path.join(args.data_dir, "val_stories.json")) as f:
        stories = json.load(f)
    if args.max_stories:
        stories = stories[:args.max_stories]
    n_bytes = sum(len(s.encode("utf-8")) for s in stories) + len(stories)

    results = {}
    os.makedirs("results", exist_ok=True)
    out_path = os.path.join("results", "llama2c_bpb.json")
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
    for name in args.models:
        ckpt_rel, tok_src = MODELS[name]
        src, rel = tok_src.split(":", 1)
        tok_path = fetch((hf if src == "hf" else GH) + "/" + rel,
                         os.path.join(args.cache, rel))
        sp = SentencePieceProcessor(model_file=tok_path)
        ids = []
        for s in stories:
            ids.append(sp.bos_id())
            ids.extend(sp.encode(s))
        tokens = np.asarray(ids, dtype=np.int32)

        ckpt = torch.load(fetch(f"{hf}/{ckpt_rel}", os.path.join(args.cache, ckpt_rel)),
                          map_location=device, weights_only=False)
        margs = l2c.ModelArgs(**ckpt["model_args"])
        model = l2c.Transformer(margs)
        model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
        model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        bs = margs.max_seq_len
        nats, count = eval_tokens(lambda x: model(x, x), tokens, bs, min(args.stride, bs),
                                  args.batch_size, device, autocast(device))
        loss = nats / count
        tpb = len(tokens) / n_bytes
        bpb = loss * tpb / math.log(2)
        results[name] = {"n_params": n_params, "vocab_size": margs.vocab_size,
                         "val_loss": loss, "tokens_per_byte": tpb, "bits_per_byte": bpb,
                         "n_stories": len(stories)}
        print(f"{name}: {n_params/1e6:.2f}M params | loss {loss:.4f} nats/token | "
              f"{tpb:.4f} tokens/byte | {bpb:.4f} bits/byte")
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()

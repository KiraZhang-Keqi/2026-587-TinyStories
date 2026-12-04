"""Prepare TinyStories V2 for training (like nanoGPT's data/shakespeare/prepare.py).

1. Downloads TinyStoriesV2-GPT4-{train,valid}.txt from Hugging Face (about 2.2 GB).
2. Trains a small byte-level BPE tokenizer (default 4096 tokens) on a sample of train stories.
3. Writes train.bin / val.bin (uint16 token ids; each story ends with <|endoftext|>).
4. Writes meta.json with vocab size and, for the val split, the number of tokens and
   UTF-8 bytes, so that loss per token can be turned into bits per byte.

Why a custom 4096 tokenizer instead of GPT-2's 50257: with GPT-2's vocabulary the token
embedding alone is 50257 x d numbers, e.g. 3.2M at d=64, which would make a "1M" model
impossible. TinyStories uses a tiny vocabulary, so 4096 tokens cover it well (llama2.c
also trains custom small vocabularies for its smallest models). Bits per byte makes the
results comparable across tokenizers anyway.

Usage:
    python data/tinystories/prepare.py                  # full data
    python data/tinystories/prepare.py --max_stories 20000   # quick test
    python data/tinystories/prepare.py --local_dir /path/with/txt/files
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "val": "TinyStoriesV2-GPT4-valid.txt"}
EOT = "<|endoftext|>"


def download(fname, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"already have {dest}")
        return
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/datasets/roneneldan/TinyStories/resolve/main/{fname}"
    print(f"downloading {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done, t0 = 0, time.time()
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r  {done/1e6:8.0f} / {total/1e6:.0f} MB  "
                                 f"({done/1e6/max(time.time()-t0,1e-3):.0f} MB/s)")
                sys.stdout.flush()
    print()
    os.replace(tmp, dest)


def read_stories(path, max_stories=None):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    stories = [s.strip() for s in text.split(EOT)]
    stories = [s for s in stories if s]
    if max_stories:
        stories = stories[:max_stories]
    return stories


def train_tokenizer(stories, vocab_size, sample, seed=1337):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    rng = random.Random(seed)
    sample_stories = stories if len(stories) <= sample else rng.sample(stories, sample)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=True)
    tok.train_from_iterator(sample_stories, trainer=trainer)
    return tok


def encode_to_bin(tok, stories, out_path, batch=20000):
    eot_id = tok.token_to_id(EOT)
    n_tokens, n_bytes = 0, 0
    with open(out_path, "wb") as f:
        for i in range(0, len(stories), batch):
            chunk = stories[i:i + batch]
            encs = tok.encode_batch(chunk, add_special_tokens=False)
            ids = []
            for e in encs:
                ids.extend(e.ids)
                ids.append(eot_id)
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            n_tokens += len(arr)
            # bytes of story text + 1 byte for the separator that <|endoftext|> stands for
            n_bytes += sum(len(s.encode("utf-8")) for s in chunk) + len(chunk)
            sys.stdout.write(f"\r  {out_path}: {min(i+batch, len(stories))}/{len(stories)} stories")
            sys.stdout.flush()
    print()
    return n_tokens, n_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab_size", type=int, default=4096)
    ap.add_argument("--tokenizer_sample", type=int, default=300_000,
                    help="number of train stories used to train the tokenizer")
    ap.add_argument("--max_stories", type=int, default=None,
                    help="only use the first N stories of each split (for quick tests)")
    ap.add_argument("--local_dir", default=None,
                    help="folder that already holds the two TinyStoriesV2 txt files")
    ap.add_argument("--out_dir", default=HERE)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    paths = {}
    for split, fname in FILES.items():
        if args.local_dir:
            paths[split] = os.path.join(args.local_dir, fname)
        else:
            paths[split] = os.path.join(args.out_dir, fname)
            download(fname, paths[split])

    print("reading stories ...")
    train = read_stories(paths["train"], args.max_stories)
    val = read_stories(paths["val"], args.max_stories)
    print(f"train stories: {len(train):,}   val stories: {len(val):,}")

    print(f"training BPE tokenizer, vocab {args.vocab_size} ...")
    tok = train_tokenizer(train, args.vocab_size, args.tokenizer_sample)
    tok_path = os.path.join(args.out_dir, "tokenizer.json")
    tok.save(tok_path)

    print("encoding ...")
    tr_tokens, tr_bytes = encode_to_bin(tok, train, os.path.join(args.out_dir, "train.bin"))
    va_tokens, va_bytes = encode_to_bin(tok, val, os.path.join(args.out_dir, "val.bin"))

    # also save the val stories as text, used for the llama2.c comparison
    with open(os.path.join(args.out_dir, "val_stories.json"), "w") as f:
        json.dump(val, f)

    meta = {
        "tokenizer": "byte-level BPE (HF tokenizers)",
        "tokenizer_path": "tokenizer.json",
        "vocab_size": tok.get_vocab_size(),
        "eot_id": tok.token_to_id(EOT),
        "train_tokens": tr_tokens, "train_bytes": tr_bytes, "train_stories": len(train),
        "val_tokens": va_tokens, "val_bytes": va_bytes, "val_stories": len(val),
        "val_tokens_per_byte": va_tokens / va_bytes,
        "byte_convention": "UTF-8 bytes of each stripped story + 1 byte per story for the "
                           "separator that <|endoftext|> stands for",
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

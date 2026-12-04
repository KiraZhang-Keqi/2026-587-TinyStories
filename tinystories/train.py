"""Train a GPT on TinyStories with a fixed wall-clock budget.

Based on nanoGPT's train.py, with three changes for this project:
  * training stops after `time_budget_min` minutes of training time (eval time and the
    first, compiling step are not counted), so every model size gets the same budget;
  * the learning rate follows a cosine curve over that time budget, so every run
    finishes its schedule exactly when its time runs out;
  * val loss is logged against training time AND tokens seen, to out_dir/log.jsonl.

Usage:
    python train.py configs/m5.py
    python train.py configs/m5.py --time_budget_min=10 --batch_size=32
"""
import ast
import json
import math
import os
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch

from model import GPT, GPTConfig

# ---------------------------------------------------------------- defaults
out_dir = "out/default"
data_dir = "data/tinystories"
# model
n_layer, n_head, n_embd = 6, 6, 384
block_size = 512
dropout = 0.0
bias = False
# optimisation
batch_size = 64            # sequences per micro-batch
grad_accum = 1             # micro-batches per optimizer step
learning_rate = 1e-3
min_lr_ratio = 0.1         # final lr = learning_rate * min_lr_ratio
warmup_iters = 200
weight_decay = 0.1
beta1, beta2 = 0.9, 0.95
grad_clip = 1.0
# budget / logging
time_budget_min = 30.0     # minutes of training time
max_iters = 10**9          # safety stop
eval_interval_sec = 60.0   # evaluate val loss every this many seconds of training time
eval_iters = 50            # val batches per evaluation (fixed batches, same every time)
log_interval = 50          # print every N steps
ckpt_interval_min = 10.0   # also save a checkpoint every N minutes of training time
# system
device = "auto"
dtype = "auto"             # bfloat16 on GPUs that support it, else float32
compile = True
seed = 1337
# ------------------------------------------------------------------------

config_keys = [k for k, v in list(globals().items())
               if not k.startswith("_") and isinstance(v, (int, float, bool, str))]


def apply_config(argv):
    g = globals()
    for arg in argv:
        if not arg.startswith("--"):
            print(f"config file: {arg}")
            exec(open(arg).read(), g)
        else:
            key, val = arg[2:].split("=", 1)
            assert key in g, f"unknown config key {key}"
            try:
                val = ast.literal_eval(val)
            except (ValueError, SyntaxError):
                pass
            print(f"override {key} = {val!r}")
            g[key] = val


apply_config(sys.argv[1:])
config = {k: globals()[k] for k in config_keys}

if device == "auto":
    device = "cuda" if torch.cuda.is_available() else (
        "mps" if torch.backends.mps.is_available() else "cpu")
device_type = "cuda" if "cuda" in device else ("mps" if "mps" in device else "cpu")
if dtype == "auto":
    dtype = "bfloat16" if device_type == "cuda" and torch.cuda.is_bf16_supported() else "float32"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = nullcontext() if dtype == "float32" else torch.autocast(device_type=device_type, dtype=ptdtype)
if device_type != "cuda":
    compile = False

torch.manual_seed(seed)
np.random.seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
os.makedirs(out_dir, exist_ok=True)

with open(os.path.join(data_dir, "meta.json")) as f:
    meta = json.load(f)
vocab_size = meta["vocab_size"]


def get_batch(split, offsets=None):
    data = np.memmap(os.path.join(data_dir, f"{split}.bin"), dtype=np.uint16, mode="r")
    if offsets is None:
        offsets = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    x = torch.from_numpy(np.stack([data[i:i + block_size].astype(np.int64) for i in offsets]))
    y = torch.from_numpy(np.stack([data[i + 1:i + 1 + block_size].astype(np.int64) for i in offsets]))
    if device_type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


# fixed val batches, so val loss curves are not noisy from batch choice
_val_len = len(np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r"))
_rs = np.random.RandomState(0)
val_offsets = [_rs.randint(0, _val_len - block_size - 1, size=batch_size) for _ in range(eval_iters)]

model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  vocab_size=vocab_size, dropout=dropout, bias=bias)
model = GPT(GPTConfig(**model_args)).to(device)
n_total, n_nonemb = model.num_params()
print(f"model: {n_total/1e6:.3f}M learned numbers ({n_nonemb/1e6:.3f}M non-embedding)")
optimizer = model.configure_optimizer(weight_decay, learning_rate, (beta1, beta2), device_type)
raw_model = model
if compile:
    print("compiling (the first step will be slow; it is not counted in the budget)")
    model = torch.compile(model)

budget_s = time_budget_min * 60.0
tokens_per_step = batch_size * grad_accum * block_size


def lr_at(it, train_time):
    if it < warmup_iters:
        return learning_rate * (it + 1) / warmup_iters
    frac = min(train_time / budget_s, 1.0)
    min_lr = learning_rate * min_lr_ratio
    return min_lr + 0.5 * (learning_rate - min_lr) * (1 + math.cos(math.pi * frac))


@torch.no_grad()
def eval_val():
    model.eval()
    losses = []
    for off in val_offsets:
        x, y = get_batch("val", off)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_ckpt(name, extra):
    ckpt = {"model": raw_model.state_dict(), "model_args": model_args, "config": config,
            "n_params": n_total, "n_params_nonemb": n_nonemb, **extra}
    torch.save(ckpt, os.path.join(out_dir, name))


log_f = open(os.path.join(out_dir, "log.jsonl"), "w")


def log(rec):
    log_f.write(json.dumps(rec) + "\n")
    log_f.flush()


def sync():
    if device_type == "cuda":
        torch.cuda.synchronize()


log({"type": "meta", "n_params": n_total, "n_params_nonemb": n_nonemb, "config": config,
     "tokens_per_step": tokens_per_step, "device": device, "dtype": dtype,
     "gpu": torch.cuda.get_device_name() if device_type == "cuda" else device_type})

it, tokens, train_time = 0, 0, 0.0
next_eval, next_ckpt = 0.0, ckpt_interval_min * 60
wall0 = time.time()
smooth_loss = None
x, y = get_batch("train")
while True:
    # ---- evaluation (not counted in the training budget)
    if train_time >= next_eval or train_time >= budget_s or it >= max_iters:
        vl = eval_val()
        print(f"[eval] step {it} | tokens {tokens/1e6:.1f}M | train time {train_time/60:.2f} min"
              f" | val loss {vl:.4f}")
        log({"type": "eval", "step": it, "tokens": tokens, "train_time": train_time,
             "wall_time": time.time() - wall0, "val_loss": vl, "train_loss": smooth_loss})
        next_eval += eval_interval_sec
    if train_time >= budget_s or it >= max_iters:
        break
    if train_time >= next_ckpt:
        save_ckpt("ckpt.pt", {"step": it, "tokens": tokens, "train_time": train_time})
        next_ckpt += ckpt_interval_min * 60

    # ---- one optimizer step
    sync()
    t0 = time.time()
    lr = lr_at(it, train_time)
    for g in optimizer.param_groups:
        g["lr"] = lr
    for micro in range(grad_accum):
        with ctx:
            _, loss = model(x, y)
            loss = loss / grad_accum
        x, y = get_batch("train")  # prefetch next batch while the GPU works
        loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    lossf = loss.item() * grad_accum  # also synchronises
    dt = time.time() - t0
    if it == 0:
        print(f"first step (incl. compile) took {dt:.1f}s, not counted")
    else:
        train_time += dt
    it += 1
    tokens += tokens_per_step
    smooth_loss = lossf if smooth_loss is None else 0.95 * smooth_loss + 0.05 * lossf
    if it % log_interval == 0:
        print(f"step {it} | loss {lossf:.4f} | lr {lr:.2e} | {dt*1000:.0f} ms/step | "
              f"{tokens_per_step/dt/1e3:.0f}k tok/s | {train_time/60:.2f}/{time_budget_min:.0f} min")

final = {"step": it, "tokens": tokens, "train_time": train_time,
         "wall_time": time.time() - wall0}
save_ckpt("ckpt.pt", final)
log({"type": "final", **final})
print(f"done: {it} steps, {tokens/1e6:.1f}M tokens, {train_time/60:.1f} min training time")

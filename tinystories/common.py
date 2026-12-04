"""Small helpers shared by the evaluation scripts."""
import json
import os

import torch

from model import GPT, GPTConfig


def pick_device(device="auto"):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(run_dir, device):
    ckpt = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_args"]))
    sd = {k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, ckpt


def load_meta(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        return json.load(f)


def load_tokenizer(data_dir):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(data_dir, "tokenizer.json"))


def autocast(device):
    if device.startswith("cuda") and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    from contextlib import nullcontext
    return nullcontext()

"""Copy checkpoints for a laptop demo: weights in float16, nothing else.

Usage (on the GPU machine, from the tinystories folder):
    python slim_ckpt.py out/m1 out/m5 out/m20 out/m90 --out demo_ckpt
Writes demo_ckpt/<run>/ckpt.pt and copies data/tinystories/{tokenizer.json,meta.json}
to demo_ckpt/data/, plus demo.py, model.py, common.py and prompts.json,
so the folder is all a laptop needs to run the demo.
"""
import argparse
import os
import shutil

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="demo_ckpt")
    ap.add_argument("--data_dir", default="data/tinystories")
    args = ap.parse_args()
    for run in args.runs:
        ck = torch.load(os.path.join(run, "ckpt.pt"), map_location="cpu", weights_only=False)
        sd = {k.removeprefix("_orig_mod."): v.half() if v.is_floating_point() else v
              for k, v in ck["model"].items()}
        keep = {k: ck[k] for k in ("model_args", "n_params", "n_params_nonemb", "step", "tokens") if k in ck}
        dst = os.path.join(args.out, os.path.basename(os.path.normpath(run)))
        os.makedirs(dst, exist_ok=True)
        torch.save({"model": sd, **keep}, os.path.join(dst, "ckpt.pt"))
        mb = os.path.getsize(os.path.join(dst, "ckpt.pt")) / 1e6
        print(f"{run} -> {dst}/ckpt.pt ({mb:.0f} MB)")
    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    for f in ("tokenizer.json", "meta.json"):
        shutil.copy(os.path.join(args.data_dir, f), os.path.join(args.out, "data", f))
    for f in ("demo.py", "demo_web.py", "model.py", "common.py", "prompts.json"):  # make the folder self-contained
        if os.path.exists(f):
            shutil.copy(f, os.path.join(args.out, f))
    print(f"tokenizer, meta and demo code -> {args.out}/")
    print(f"on the laptop: cd {args.out} && python demo.py " +
          " ".join(os.path.basename(os.path.normpath(r)) for r in args.runs) + " --data_dir data")


if __name__ == "__main__":
    main()

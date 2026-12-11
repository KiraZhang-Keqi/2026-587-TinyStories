# How Small Can a Story Model Be? (TinyStories)

Training GPT-style language models of four sizes (1M to 90M parameters) on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) under the **same fixed compute budget of 30 minutes each**, then asking: at what size do the stories become coherent?

The code is adapted from [nanoGPT](https://github.com/karpathy/nanoGPT) and is self-contained (no need to clone nanoGPT).

**Contents**

1. [Key results](#key-results)
2. [Two demos](#two-demos): [Demo 1, replay HTML (offline)](#demo-1-replay-demo-offline-html) and [Demo 2, live generation](#demo-2-live-demo-real-time-generation)
3. [Setup](#setup)
4. [Repository layout](#repository-layout)
5. [Reproducing every experiment](#reproducing-every-experiment) (steps 0–11)
6. [Caveats](#caveats)

---

## Key results

| Model | Layers × width | Params | Non-emb. params | Steps | Tokens seen | Val loss | **Bits/byte** ↓ (95% CI) | Grammar | Consistency | Creativity | Coherent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m1  | 6 × 96   | 1.11M  | 0.66M  | 58,622 | 3,842M | 1.5919 | 0.5795 [0.5776, 0.5815] | 5.46 | 2.18 | 3.42 | 0.04 |
| m5  | 5 × 256  | 5.11M  | 3.93M  | 32,432 | 2,125M | 1.2298 | 0.4477 [0.4461, 0.4494] | 6.96 | 3.78 | 4.44 | 0.28 |
| **m20** | 10 × 384 | 19.47M | 17.70M | 11,709 | 767M | **1.1063** | **0.4028** [0.4012, 0.4043] | **7.82** | **5.10** | **5.16** | **0.68** |
| m90 | 12 × 768 | 88.49M | 84.95M | 3,509  | 230M   | 1.1397 | 0.4149 [0.4133, 0.4165] | 7.54 | 4.38 | 4.68 | 0.46 |

Grammar, consistency and creativity are scored 1–10; *Coherent* is the fraction of stories judged coherent. The story scores above are from **Claude as a blind LLM judge** (all 200 stories shuffled, model names hidden). One human rater also scored the same 200 stories blind; agreement with Claude is Spearman ρ = 0.80 / 0.87 / 0.78 (grammar / consistency / creativity) and Cohen's κ = 0.70 for coherent. 95% bootstrap confidence intervals for the story scores are in [`results/results.md`](results/results.md).

**Wide vs. deep at ~20M parameters** (same 30-minute budget):

| Model | Layers × width | Params | Tokens seen | **Bits/byte** ↓ (95% CI) |
|---|---|---|---|---|
| m20_wide | 4 × 576  | 18.58M | 1,822M | **0.3897** [0.3882, 0.3912] |
| m20 (baseline) | 10 × 384 | 19.47M | 767M | 0.4028 [0.4012, 0.4043] |
| m20_deep | 18 × 288 | 19.2M  | 986M | 0.3958 [0.3942, 0.3973] |

Bits-per-byte CIs are story-level paired bootstrap intervals (`bootstrap_bpb.py`); e.g. m20 − m90 = −0.0122 [−0.0124, −0.0119], so the 20M model is reliably better than the 90M model under this budget. Full output: [`report/bpb_bootstrap_vm_output.txt`](report/bpb_bootstrap_vm_output.txt).

**Findings**

- **Under a fixed compute budget, the 20M model wins** among the four sizes. m20 has the lowest bits per byte and the best scores on every story metric.
- **m90 is undertrained.** It is 4.5× larger than m20, but in 30 minutes it only saw 230M tokens (vs. 767M for m20), so it ends up slightly worse.
- **Coherence emerges between 5M and 20M parameters.** The share of coherent stories goes 4% → 28% → 68% from m1 to m5 to m20.
- **The smallest models see the most data but can't use it.** m1 went through 3.8B tokens (several epochs) and still writes mostly incoherent stories.
- **At ~20M, shape matters through speed.** The wide-and-shallow model runs faster, sees 2.4× more tokens than m20 in 30 minutes, and gets the best bits per byte of all runs.

![Validation loss curves](results/loss_curves.png)

### Comparison with llama2.c

The [llama2.c](https://github.com/karpathy/llama2.c) TinyStories models were evaluated on **the same validation text** with the same bits-per-byte calculation (different tokenizer, so bits per byte is the fair comparison). Results: [`results/llama2c_bpb.json`](results/llama2c_bpb.json).

| llama2.c model | Bits/byte |
|---|---|
| stories260K | 0.9195 |
| stories15M  | 0.3991 |
| stories42M  | 0.3260 |
| stories110M | 0.2846 |

---

## Two demos

There are two ways to see the models side by side. Both live in [`demo/`](demo/).

| | **Demo 1: Replay (offline)** | **Demo 2: Live generation** |
|---|---|---|
| File | `demo/TinyStories_replay_demo.html` | `demo/demo_web.py` (+ `demo/demo.py`, `demo/slim_ckpt.py`) |
| What it shows | The pre-generated stories from the experiment, replayed word by word | New stories generated in real time for any opening you type |
| Needs | Only a web browser | Python + PyTorch + trained checkpoints (`out/`), GPU or a laptop (mps / cpu) |
| Internet | Not needed | Not needed (local server on port 7860) |
| Models | m1, m5, m20, m90, m20_wide, m20_deep, with blind scores and bits per byte | Any checkpoints you pass in |

### Demo 1: Replay demo (offline HTML)

`demo/TinyStories_replay_demo.html` is a single self-contained file: all stories, scores and code are inside it. It loads nothing from the internet and needs no Python, server, GPU or checkpoints.

**How to open it**

- **Mac:** double-click the file in Finder (opens in your default browser), or right-click → *Open With* → Chrome / Safari. From a terminal: `open demo/TinyStories_replay_demo.html`
- **Windows:** double-click it, or right-click → *Open with* → Chrome / Edge.
- **Linux:** `xdg-open demo/TinyStories_replay_demo.html`
- **Any browser:** drag the file into a browser window, or press Cmd+O / Ctrl+O and choose it.
- **From GitHub:** GitHub shows `.html` files as source code, not as a page. Open the file on GitHub, click *Download raw file* (the download icon), then open the downloaded file as above.

If a browser ever refuses a local file, serve the folder and open the address instead:

```bash
python -m http.server 8000 --directory demo    # then open http://localhost:8000/TinyStories_replay_demo.html
```

**How to use it**

| Control | What it does |
|---|---|
| *Opening* buttons, or keys `1`–`9`, `0` | Pick one of the 10 story openings |
| *View* buttons, or `V` | Switch between the four sizes and the wide/deep comparison |
| *Sample* buttons, or `S` | Next of the 5 samples for this opening |
| *Speed* slider | Replay speed |
| *▶ Play*, or `Space` | Replay the stories word by word |
| *Show all* | Show the full stories at once |

For a presentation, go full screen (Ctrl+Cmd+F on Mac, F11 on Windows/Linux).

### Demo 2: Live demo (real-time generation)

`demo/demo_web.py` starts a small local web server (Python standard library + PyTorch, nothing extra to install). You type or pick an opening, and every model writes its continuation side by side, streaming token by token, with each model's size and speed. All models use the same prompt and seed, so differences come from the model alone. It needs trained checkpoints (`out/<run>/ckpt.pt`), which are not in the repo: train them first (steps 0–5 below). Run all commands from the repository root.

**Option A: run on the GPU machine, view in your laptop's browser**

```bash
# on the GPU machine (inside tmux)
python demo/demo_web.py out/m1 out/m5 out/m20 out/m90
python demo/demo_web.py out/m1 out/m5 out/m20 out/m90 out/m20_wide out/m20_deep   # with wide/deep
```

The server listens on `127.0.0.1:7860`, so it is only reachable through an SSH tunnel. On your **laptop**, open a second terminal and forward the port:

```bash
ssh -L 7860:localhost:7860 <user>@<gpu-machine>      # add -i <your key> if you normally use one
```

Keep that terminal open, then open **http://localhost:7860** in your laptop's browser.

**Option B: run entirely on a laptop** (Apple Silicon `mps` or CPU; no GPU machine needed during the talk)

```bash
# 1. on the GPU machine: small fp16 copies of the checkpoints + tokenizer + demo code
python demo/slim_ckpt.py out/m1 out/m5 out/m20 out/m90 out/m20_wide out/m20_deep --out demo_ckpt

# 2. copy the folder to the laptop (run this on the laptop)
scp -r <user>@<gpu-machine>:<path-to-repo>/demo_ckpt .

# 3. on the laptop
pip install torch tokenizers numpy
cd demo_ckpt
python demo_web.py m1 m5 m20 m90 m20_wide m20_deep --data_dir data    # picks mps on Apple Silicon, else cpu
```

Then open **http://localhost:7860**. `demo_ckpt/` is self-contained: the checkpoints, `data/tokenizer.json`, `data/meta.json`, `demo.py`, `demo_web.py`, `model.py`, `common.py` and `prompts.json`.

Useful flags: `--max_new_tokens 250`, `--temperature 0.8`, `--top_k 0`, `--seed 1234`, `--device auto|cuda|mps|cpu`, `--port 7860`.

**Terminal version** (no browser): `demo/demo.py` takes the same arguments and streams each model's story one after another.

```bash
python demo/demo.py out/m1 out/m5 out/m20 out/m90                 # on the GPU machine
python demo/demo.py out/m1 out/m20 --prompt "Tom had a red kite."
cd demo_ckpt && python demo.py m1 m5 m20 m90 --data_dir data      # on a laptop
```

At the prompt: type an opening, a number 1–10 for one of `prompts.json`, Enter for a random one, `s` to change the seed, `q` to quit.

**Tip for presentations:** start Demo 2, and keep Demo 1 open in another tab as a fallback in case the network or the GPU machine is unavailable (the VM may switch itself off after a period of inactivity).

---

## Setup

| | |
|---|---|
| Data | TinyStories V2 (train 2,717,495 stories / 552.5M tokens; validation 27,630 stories / 5.58M tokens, used as the test set) |
| Tokenizer | Custom 4,096-token byte-level BPE (shared by all models) |
| Context | 512 tokens |
| Batch | 128 sequences = 65,536 tokens per optimizer step |
| Budget | 30 minutes of training per model (excludes eval and the first `torch.compile` step) |
| LR schedule | 200-step warmup, then cosine decay to 1/10 based on elapsed time / 30 min |
| Hardware | Jetstream2, NVIDIA GRID A100X-10C (a 10 GB vGPU slice of an A100), 8 CPUs, 30 GB RAM |

Because the GPU is a 10 GB slice, each config uses a smaller micro-batch with gradient accumulation so that every model still takes 128 sequences per optimizer step. Peak GPU memory measured by `check_memory.sh`: m1 1.43 GB, m5 2.30 GB, m20 2.86 GB, m90 4.26 GB. The wide/deep configs use `batch_size = 32, grad_accum = 4`.

**Why not the GPT-2 tokenizer?** Its 50,257-token vocabulary would need 3.2M embedding parameters even at width 64, making a 1M model impossible. TinyStories uses simple vocabulary, so 4,096 tokens is enough.

### Evaluation details

- **Bits per byte** = loss per token (nats) × tokens per byte ÷ ln 2. Bytes = UTF-8 bytes of each story + 1 byte per story for the `<|endoftext|>` separator. llama2.c is measured the same way.
- **Full validation eval** uses overlapping windows (size 512, stride 256), so every token is scored exactly once with at least 256 tokens of context.
- **Bits-per-byte CIs** (`bootstrap_bpb.py`): per-token losses are summed per story, stories are resampled with replacement, and differences between models use the same resampled stories (paired).
- **Story generation:** each model writes 50 stories (10 shared openings × 5 samples, temperature 0.8).
- **Judging** follows the TinyStories paper: the judge sees the opening and the continuation after `***`, and scores grammar, consistency and creativity (1–10) plus coherent yes/no.
- **Score CIs** are 95% bootstrap intervals over stories (10,000 resamples). The report also gives prompt-clustered bootstrap intervals, because the 5 stories that share an opening are correlated.

---

## Repository layout

| Path | What it does |
|---|---|
| `data/tinystories/prepare.py` | Downloads TinyStories V2, trains the 4,096-token BPE tokenizer, writes `train.bin` / `val.bin` / `meta.json` / `tokenizer.json` |
| `model.py`, `common.py` | GPT model (nanoGPT, slightly trimmed) and shared helpers (load model / tokenizer, pick device) |
| `train.py` | Trains for a fixed **wall-clock time** with time-based cosine LR; logs val loss vs. time and tokens to `out/<run>/log.jsonl` |
| `configs/*.py` | `smoke` (5-min test), `m1` / `m5` / `m20` / `m90`, `m20_wide` / `m20_deep` |
| `check_memory.sh` | Runs 40 steps of each config and prints peak GPU memory and tokens/s |
| `run_all.sh` | Trains the four sizes, then runs eval, generation and the report |
| `run_wide_deep.sh` | Trains `m20_wide` and `m20_deep`, then eval and generation |
| `eval_bpb.py` | Full validation loss and bits per byte → `out/<run>/eval.json` |
| `bootstrap_bpb.py` | Story-level bootstrap CIs for bits per byte → `results/bpb_bootstrap.json` |
| `compare_llama2c.py` | Bits per byte of llama2.c models on the same validation text |
| `generate.py` | 10 openings (`prompts.json`) × 5 samples = 50 stories per model → `out/<run>/stories.jsonl` |
| `judge.py` | Blind scoring: `prepare` / `llm` / `human` / `summarize` |
| `report.py` | Loss curves, results table and example stories |
| `results/`, `results_wd/` | Main and wide/deep results (`results.md`, `loss_curves.png`, `stories.md`) |
| `judge/` | Main blind round: `blind.jsonl`, `key.json`, `human_sheet.csv` (blank), `claude_sheet_filled.csv`, `human_sheet_filled.csv`, scores and summaries |
| `judge_wd/` | Wide/deep blind round: same files, `claude_sheet_wd_filled.csv` |
| `report/` | Written report: `report.tex`, `analysis.py`, `figs.py`, figures, `TinyStories_report.pdf` |
| `demo/` | The two demos: `TinyStories_replay_demo.html` (Demo 1, offline replay) and `demo_web.py` (Demo 2, live, browser), plus `demo.py` (live, terminal) and `slim_ckpt.py` (shrink checkpoints for a laptop) |

Checkpoints (`out/`) and data (`data/tinystories/*.bin`) are not in the repo because of their size; the steps below recreate them.

---

## Reproducing every experiment

**Requirements:** a CUDA GPU with ≥ 10 GB memory, Python 3.10+, ~6 GB RAM and ~5 GB disk for data prep. Total GPU time is about 3.5 hours (2.2 h for the four sizes, 1.1 h for wide/deep, plus evaluation). All commands are run from the repository root.

> **Note on wall-clock budgets.** Training stops after 30 minutes, not after a fixed number of steps. On a faster or slower GPU the models will see a different number of tokens, so bits per byte will not match the table exactly. The *ordering* of the models is what should reproduce. Steps and tokens on our hardware are listed above.

### Step 0. Environment

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt
pip install scipy                                      # only needed for report/analysis.py
nvidia-smi                                             # check the GPU is visible
```

Use `tmux` for anything long so that a closed laptop or dropped SSH connection doesn't kill the job:

```bash
tmux new -s train        # detach: Ctrl-b then d;  re-attach: tmux attach -t train
```

**vGPU note:** on the Jetstream2 GRID vGPU, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is **not supported**. Don't set it.

### Step 1. Prepare data (~10–20 min, downloads ~2.2 GB)

```bash
python data/tinystories/prepare.py
```

Writes `data/tinystories/{train.bin, val.bin, meta.json, tokenizer.json}`. `meta.json` should report 552,500,741 train tokens and 5,578,132 validation tokens.

### Step 2. Smoke test (~5 min)

```bash
python train.py configs/smoke.py
python eval_bpb.py out/smoke
python generate.py out/smoke --samples_per_prompt 2
```

### Step 3. Check GPU memory (~5–8 min)

```bash
./check_memory.sh                      # m1 m5 m20 m90
./check_memory.sh m20_wide m20_deep    # the wide/deep configs
```

Each line shows peak memory and tokens/s. If a config is close to the GPU's limit or runs out of memory, halve its `batch_size` and double `grad_accum` in `configs/<run>.py`. Tokens per optimizer step stay at 65,536, so results are not affected.

### Step 4. Train and evaluate the four sizes (~2.2 h)

```bash
./run_all.sh
```

Trains m1 → m5 → m20 → m90 for 30 minutes each, then runs `eval_bpb.py`, `generate.py` and `report.py` on all four. Re-running skips models that already finished. Follow progress with `tail -f logs/m20.txt`.

The same thing one piece at a time:

```bash
python train.py configs/m20.py                          # one model -> out/m20/
python eval_bpb.py out/m1 out/m5 out/m20 out/m90         # -> out/<run>/eval.json
python generate.py out/m1 out/m5 out/m20 out/m90         # -> out/<run>/stories.jsonl
python report.py out/m1 out/m5 out/m20 out/m90           # -> results/
```

### Step 5. Wide vs. deep (~1.1 h)

```bash
./run_wide_deep.sh
```

Trains `m20_wide` (4 × 576) and `m20_deep` (18 × 288) for 30 minutes each, then runs `eval_bpb.py` and `generate.py`. m20 from step 4 is the middle point.

### Step 6. Bootstrap CIs for bits per byte (~15 min, GPU)

```bash
python bootstrap_bpb.py out/m1 out/m5 out/m20 out/m90 out/m20_wide out/m20_deep
```

Prints each model's bits per byte with a 95% CI and every pairwise difference, and writes `results/bpb_bootstrap.json`. (If the script is in `report/`, copy it to the repository root first; it imports `common.py`.)

### Step 7. Compare with llama2.c (~10 min)

```bash
python compare_llama2c.py      # downloads the llama2.c checkpoints, writes results/llama2c_bpb.json
```

### Step 8. Blind scoring, main round (m1 / m5 / m20 / m90)

**8a. Build the blind set.** Shuffles all 200 stories and hides model names.

```bash
python judge.py prepare out/m1 out/m5 out/m20 out/m90
```

Creates `judge/blind.jsonl` (what the judge sees), `judge/key.json` (id → model; don't open it before scoring by hand) and `judge/human_sheet.csv` (the same stories as a spreadsheet). The default `--seed 0` gives the same shuffle we used.

**8b. Claude scores.** Either through the API:

```bash
export ANTHROPIC_API_KEY=...
python judge.py llm --name claude              # claude-opus-5-5 by default; add --limit 5 to try it out
python judge.py summarize --scores judge/claude_scores.jsonl
```

or, as we did, import Claude's filled-in sheet:

```bash
python judge.py human --csv judge/claude_sheet_filled.csv --name claude
python judge.py summarize --scores judge/claude_scores.jsonl      # -> judge/summary_claude.json
```

`--name claude` labels the outputs `claude_*`, so they are not mistaken for human scores.

**8c. Human scores.** Open `judge/human_sheet.csv` in Excel / Numbers / Google Sheets, fill in `grammar`, `consistency`, `creativity` (1–10) and `coherent (1/0)` for every row, save it as CSV `judge/human_sheet_filled.csv`, then:

```bash
python judge.py human --csv judge/human_sheet_filled.csv          # --name human is the default
python judge.py summarize --scores judge/human_scores.jsonl       # -> judge/summary_human.json
```

**8d. Rebuild the results table** so it includes the judge summaries:

```bash
python report.py out/m1 out/m5 out/m20 out/m90                    # -> results/results.md
```

### Step 9. Blind scoring, wide/deep round

A separate blind round (100 stories: 50 each from `m20_wide` and `m20_deep`) in its own folder:

```bash
python judge.py prepare out/m20_wide out/m20_deep --out judge_wd
python judge.py human --csv judge_wd/claude_sheet_wd_filled.csv --name claude --out judge_wd
python judge.py summarize --scores judge_wd/claude_scores.jsonl --out judge_wd
python report.py out/m20 out/m20_wide out/m20_deep --out results_wd --judge_dir judge_wd
```

### Step 10. Statistics and figures for the report (CPU, ~1 min)

Only needs the score sheets and keys, not the GPU. Copy the inputs into `report/` under the names `analysis.py` expects:

```bash
cd report
cp ../judge/key.json                          key_main.json
cp ../judge/claude_sheet_filled.csv           claude.csv
cp ../judge/human_sheet_filled.csv            human.csv
cp ../judge/blind.jsonl                       blind.jsonl
cp ../judge_wd/key.json                       key_wd.json
cp ../judge_wd/claude_sheet_wd_filled.csv     claude_wd.csv
cp ../results/loss_curves.png                 loss_main.png
cp ../results_wd/loss_curves.png              loss_wd.png

python analysis.py     # bootstrap means/CIs (iid and prompt-clustered), Claude vs. human agreement -> results.json
python figs.py         # -> fig_loss.png, fig_forest.png, fig_boot.png
```

`analysis.py` uses a fixed seed (`20261208`) and 10,000 resamples, so the numbers match the report exactly.

### Step 11. Build the PDF report

```bash
cd report
pdflatex report.tex && pdflatex report.tex     # twice, so references resolve
```

Needs a standard TeX Live install (geometry, lmodern, amsmath, booktabs, graphicx, caption, microtype, xcolor, hyperref, enumitem, titlesec). Overleaf also works: upload `report.tex` and the `.png` figures. The bits-per-byte CIs in the report come from step 6 (`bpb_bootstrap_vm_output.txt`).

### What each step produces

| Experiment | Command | Main output |
|---|---|---|
| Four sizes, 30 min each | `./run_all.sh` | `out/m*/`, `results/results.md`, `results/loss_curves.png` |
| Full-val bits per byte | `eval_bpb.py` | `out/<run>/eval.json` |
| Bits-per-byte CIs | `bootstrap_bpb.py` | `results/bpb_bootstrap.json` |
| llama2.c comparison | `compare_llama2c.py` | `results/llama2c_bpb.json` |
| Claude blind scores | `judge.py human --name claude` | `judge/summary_claude.json` |
| Human blind scores | `judge.py human` | `judge/summary_human.json` |
| Wide vs. deep | `./run_wide_deep.sh` + step 9 | `out/m20_wide/`, `out/m20_deep/`, `results_wd/` |
| Score statistics + figures | `analysis.py`, `figs.py` | `report/results.json`, `report/fig_*.png` |
| Report | `pdflatex report.tex` | `report/report.pdf` |

Once the checkpoints exist, you can run the live demo, see [Demo 2](#demo-2-live-demo-real-time-generation).

---

## Caveats

- The GPU is a shared vGPU slice, so throughput can vary between runs; the token counts above are what each model actually saw in its 30 minutes.
- Story scores come from Claude as an LLM judge, cross-checked by **one** human rater on the main round. The wide/deep round was scored by Claude only.
- The TinyStories validation split was used as the test set (there is no separate test split), and no hyperparameters were tuned on it.
- Each configuration was trained once (one seed). The bootstrap CIs cover the sampling of validation stories, not training randomness.

## Acknowledgements

- [TinyStories](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023) for the dataset and evaluation idea
- [nanoGPT](https://github.com/karpathy/nanoGPT) and [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy
- [Jetstream2](https://jetstream-cloud.org/) for GPU access

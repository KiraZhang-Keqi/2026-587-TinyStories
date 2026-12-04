# How Small Can a Story Model Be? (TinyStories)

Training GPT-style language models of four sizes (1M to 90M parameters) on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) under the **same fixed compute budget of 30 minutes each**, then asking: at what size do the stories become coherent?

The code is adapted from [nanoGPT](https://github.com/karpathy/nanoGPT) and is self-contained (no need to clone nanoGPT).

## Key results

| Model | Layers × width | Params | Non-emb. params | Steps | Tokens seen | Val loss | **Bits/byte** ↓ | Grammar | Consistency | Creativity | Coherent |
|---|---|---|---|---|---|---|---|---|---|---|---|
| m1  | 6 × 96   | 1.11M  | 0.66M  | 58,622 | 3,842M | 1.5919 | 0.5795 | 5.46 | 2.18 | 3.42 | 0.04 |
| m5  | 5 × 256  | 5.11M  | 3.93M  | 32,432 | 2,125M | 1.2298 | 0.4477 | 6.96 | 3.78 | 4.44 | 0.28 |
| **m20** | 10 × 384 | 19.47M | 17.70M | 11,709 | 767M | **1.1063** | **0.4028** | **7.82** | **5.10** | **5.16** | **0.68** |
| m90 | 12 × 768 | 88.49M | 84.95M | 3,509  | 230M   | 1.1397 | 0.4149 | 7.54 | 4.38 | 4.68 | 0.46 |

Grammar, consistency and creativity are scored 1–10; *Coherent* is the fraction of stories judged coherent. 95% bootstrap confidence intervals are in [`results/results.md`](results/results.md).

> **Note on story scores:** the story scores were produced by **Claude as an LLM judge**, not by human raters. Scoring was blind: all 200 stories (50 per model) were shuffled and model names hidden before scoring.

**Findings**

- **Under a fixed compute budget, the 20M model wins.** m20 has the lowest bits per byte and the best scores on every story metric.
- **m90 is undertrained.** It is 4.5× larger than m20, but in 30 minutes it only saw 230M tokens (vs. 767M for m20), so it ends up slightly worse. With equal *tokens* rather than equal *time*, a larger model would be expected to win.
- **Coherence emerges between 5M and 20M parameters.** The share of coherent stories goes 4% → 28% → 68% from m1 to m5 to m20, with the biggest jump in consistency between m5 and m20.
- **The smallest models see the most data but can't use it.** m1 went through 3.8B tokens (several epochs) and still writes mostly incoherent stories.

![Validation loss curves](results/loss_curves.png)

Example stories from each model for the same prompt are in [`results/stories.md`](results/stories.md).

### Comparison with llama2.c

The [llama2.c](https://github.com/karpathy/llama2.c) TinyStories models were evaluated on **the same validation text** with the same bits-per-byte calculation (they use a different tokenizer, so bits per byte is the fair comparison). Results are in [`results/llama2c_bpb.json`](results/llama2c_bpb.json).

| llama2.c model | Bits/byte |
|---|---|
| stories260K | 0.9195 |
| stories15M  | 0.3991 |
| stories42M  | 0.3260 |
| stories110M | 0.2846 |

Our m20 (0.4028, 30 minutes on a 10 GB GPU slice) comes close to llama2.c's 15M model (0.3991), which was trained much longer.

## Setup

| | |
|---|---|
| Data | TinyStories V2 |
| Tokenizer | Custom 4,096-token BPE (shared by all models) |
| Context | 512 tokens |
| Batch | 128 sequences = 65,536 tokens per optimizer step |
| Budget | 30 minutes of training per model (excludes eval and the first `torch.compile` step) |
| LR schedule | 200-step warmup, then cosine decay to 1/10 based on elapsed time / 30 min |
| Hardware | Jetstream2, NVIDIA GRID A100X-10C (a 10 GB vGPU slice of an A100) |

Because the GPU is a 10 GB slice, the micro-batch sizes are reduced and gradient accumulation keeps the effective batch at 128 sequences for every model.

**Why not the GPT-2 tokenizer?** Its 50,257-token vocabulary would need 3.2M embedding parameters even at width 64, making a 1M model impossible. TinyStories uses simple vocabulary, so 4,096 tokens is enough. Since models are compared in bits per byte, the tokenizer choice doesn't affect the llama2.c comparison.

### Evaluation details

- **Bits per byte** = loss per token (nats) × tokens per byte ÷ ln 2. Bytes = UTF-8 bytes of each story + 1 byte per story for the `<|endoftext|>` separator. llama2.c is measured the same way (BOS as separator).
- **Full validation eval** uses overlapping windows (size 512, stride 256), so every token is scored exactly once with at least 256 tokens of context. Val loss logged during training uses only 50 fixed batches and differs slightly from the final number.
- **Story generation:** each model writes 50 stories (10 shared story openings × 5 samples).
- **Judging** follows the TinyStories paper: the judge sees the opening and the model's continuation after `***`, and scores grammar, consistency and creativity (1–10) plus coherent yes/no.
- **Confidence intervals** are 95% bootstrap intervals over stories (10,000 resamples). The 5 stories that share an opening are correlated, so the intervals may be slightly too narrow.

## Repository layout

| Path | What it does |
|---|---|
| `data/tinystories/prepare.py` | Downloads TinyStories V2, trains the 4,096-token BPE tokenizer, writes `train.bin` / `val.bin` / `meta.json` |
| `model.py` | GPT model (nanoGPT, slightly trimmed) |
| `train.py` | Trains for a fixed **wall-clock time** with time-based cosine LR; logs val loss vs. time and tokens |
| `configs/*.py` | `smoke` (5-min test), `m1` / `m5` / `m20` / `m90`, optional `m20_wide` / `m20_deep` |
| `check_memory.sh` | Runs 40 steps of each config and prints peak GPU memory and tokens/s |
| `run_all.sh` | Trains all four sizes, then runs eval, generation and the report |
| `run_wide_deep.sh` | Optional wide-vs-deep experiment at ~20M parameters |
| `eval_bpb.py` | Full validation loss and bits per byte |
| `compare_llama2c.py` | Bits per byte of llama2.c models on the same validation text |
| `generate.py` | 10 openings × 5 samples = 50 stories per model |
| `judge.py` | Blind scoring (LLM judge or human CSV) with bootstrap CIs |
| `report.py` | Loss curves, results table and example stories |
| `results/` | `results.md`, `loss_curves.png`, `stories.md`, `llama2c_bpb.json` |
| `judge/` | `blind.jsonl` (shuffled anonymous stories), `key.json` (id → model), `human_sheet.csv` (blank sheet), `claude_sheet_filled.csv` / `claude_scores.jsonl` (Claude's scores), `summary_claude.json` |

## Reproducing

Requires a CUDA GPU (≥10 GB), Python 3, and about 6 GB of RAM for data prep.

```bash
pip install -r requirements.txt
```

**1. Prepare data** (~10–20 min, downloads ~2.2 GB)

```bash
python data/tinystories/prepare.py
```

**2. Smoke test** (~5 min)

```bash
python train.py configs/smoke.py
python eval_bpb.py out/smoke
python generate.py out/smoke --samples_per_prompt 2
```

Optionally check memory first with `./check_memory.sh`. If a config runs out of memory, halve its `batch_size` and double `grad_accum` (tokens per step stay the same).

**3. Train all four sizes** (~2.2 hours; run inside `tmux`)

```bash
./run_all.sh
```

Trains m1 → m5 → m20 → m90 for 30 minutes each, then runs `eval_bpb.py`, `generate.py` and `report.py`. Re-running skips finished models. Follow progress with `tail -f logs/m20.txt`.

**4. Compare with llama2.c**

```bash
python compare_llama2c.py      # writes results/llama2c_bpb.json
```

**5. Blind scoring**

```bash
python judge.py prepare out/m1 out/m5 out/m20 out/m90
```

Then either let Claude score via the API:

```bash
export ANTHROPIC_API_KEY=...
python judge.py llm
python judge.py summarize
```

or fill in `judge/human_sheet.csv` (grammar / consistency / creativity 1–10, coherent 1/0) and import it:

```bash
python judge.py human --csv judge/human_sheet_filled.csv
python judge.py summarize --scores judge/human_scores.jsonl
```

(The scores in this repo were imported from `judge/claude_sheet_filled.csv` the same way, with `--name claude`.)

**6. Final report**

```bash
python report.py out/m1 out/m5 out/m20 out/m90
```

## Caveats

- The GPU is a shared vGPU slice, so throughput can vary between runs; the token counts above are what each model actually saw in its 30 minutes.
- Story quality was rated by an LLM judge, not people. LLM judges can be biased (e.g., toward longer or more fluent text), so treat the scores as an approximation.
- Each configuration was trained once (one seed).

## Acknowledgements

- [TinyStories](https://arxiv.org/abs/2305.07759) (Eldan & Li, 2023) for the dataset and evaluation idea
- [nanoGPT](https://github.com/karpathy/nanoGPT) and [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy
- [Jetstream2](https://jetstream-cloud.org/) for GPU access

# ~88.5M learned numbers (85M non-embedding)
# all runs: same tokenizer, 512-token context, 65,536 tokens per optimizer step, 30 min budget
block_size = 512
time_budget_min = 30.0
eval_interval_sec = 60.0
out_dir = "out/m90"
n_layer, n_head, n_embd = 12, 12, 768
batch_size, grad_accum = 64, 2   # 64 x 2 = 128 sequences per step, fits in 40 GB
learning_rate = 6e-4

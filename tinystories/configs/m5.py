# ~5.1M learned numbers (3.9M non-embedding)
# all runs: same tokenizer, 512-token context, 65,536 tokens per optimizer step, 30 min budget
block_size = 512
time_budget_min = 30.0
eval_interval_sec = 60.0
out_dir = "out/m5"
n_layer, n_head, n_embd = 5, 8, 256
batch_size, grad_accum = 128, 1
learning_rate = 2e-3

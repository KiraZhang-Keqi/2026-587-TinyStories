# ~1.1M learned numbers (0.66M non-embedding)
# all runs: same tokenizer, 512-token context, 65,536 tokens per optimizer step, 30 min budget
block_size = 512
time_budget_min = 30.0
eval_interval_sec = 60.0
out_dir = "out/m1"
n_layer, n_head, n_embd = 6, 4, 96
batch_size, grad_accum = 128, 1
learning_rate = 3e-3

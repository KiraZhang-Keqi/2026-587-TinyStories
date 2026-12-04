# 5-minute smoke test (~1.4M learned numbers): checks data, tokenizer and training
# same tokenizer and 512-token context as the real runs, but 32,768 tokens per step and 5 min
block_size = 512
time_budget_min = 30.0
eval_interval_sec = 60.0
out_dir = "out/smoke"
n_layer, n_head, n_embd = 4, 4, 128
batch_size, grad_accum = 64, 1
learning_rate = 3e-3
time_budget_min = 5.0
eval_interval_sec = 30.0

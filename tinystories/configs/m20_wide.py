# optional: wide and shallow, ~18.6M (compare with m20 = 10 x 384 and m20_deep)
# all runs: same tokenizer, 512-token context, 65,536 tokens per optimizer step, 30 min budget
block_size = 512
time_budget_min = 30.0
eval_interval_sec = 60.0
out_dir = "out/m20_wide"
n_layer, n_head, n_embd = 4, 9, 576
batch_size, grad_accum = 128, 1
learning_rate = 1e-3

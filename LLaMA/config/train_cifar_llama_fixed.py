# Fixed CIFAR-10 autoregressive image generation config.
# This path uses one image per record and a dedicated BOS token.

out_dir = 'out-cifar-llama-fixed'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = True

dataset = 'cifar10_fixed'
gradient_accumulation_steps = 1
batch_size = 32

# x has [BOS, p0, ..., p766], y has [p0, ..., p767].
block_size = 768

n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.0

learning_rate = 1e-3
max_iters = 50000
lr_decay_iters = 50000
min_lr = 1e-4
beta2 = 0.99

warmup_iters = 100

# Keep this False on Windows unless you have tested torch.compile locally.
compile = False


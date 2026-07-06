# Configuration for training LLaMA on CIFAR-10
# (English comments to avoid Windows Encoding errors)

out_dir = 'out-cifar-llama'
eval_interval = 250
eval_iters = 200
log_interval = 10

always_save_checkpoint = True

dataset = 'cifar10'
gradient_accumulation_steps = 1
batch_size = 64

# Critical parameter: Must match the sequence length from prepare.py
# If you resized images to 16x16, this must be 768 (16*16*3)
# If you used full 32x32 images, this must be 3072
block_size = 768 

# LLaMA model parameters (Small size for demo)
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

# IMPORTANT: On Windows, torch.compile is unstable and causes crashes.
# Keep this False.
compile = False
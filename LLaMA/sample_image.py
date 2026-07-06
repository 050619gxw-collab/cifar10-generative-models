import os
import torch
import torchvision.utils as vutils
import numpy as np
from PIL import Image
from model import GPTConfig, GPT
from datetime import datetime


out_dir = 'out-cifar-llama'
total_samples = 64          
mini_batch_size = 4        # 16x16 的图序列很短，显存占用小，这里可以改大一点到 16 或 32
img_size = 16               
device = 'cuda' if torch.cuda.is_available() else 'cpu'
scale_factor = 2            # 放大倍数：2倍 



ckpt_path = os.path.join(out_dir, 'ckpt.pt')
checkpoint = torch.load(ckpt_path, map_location=device)
gptconf = GPTConfig(**checkpoint['model_args'])
model = GPT(gptconf)

state_dict = checkpoint['model']
unwanted_prefix = '_orig_mod.'
for k,v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

model.load_state_dict(state_dict)
model.to(device)
model.eval()

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
generation_output_dir = os.path.join('generated_images', timestamp)
os.makedirs(generation_output_dir, exist_ok=True)
print(f"生成的图像将保存在: {generation_output_dir}")

total_len = img_size * img_size * 3
all_generated_tokens = [] 

print(f"准备生成 {total_samples} 张 16x16 的图像...")

num_batches = (total_samples + mini_batch_size - 1) // mini_batch_size

with torch.no_grad():
    for b in range(num_batches):
        start_idx = b * mini_batch_size
        end_idx = min(start_idx + mini_batch_size, total_samples)
        current_batch_size = end_idx - start_idx
        
        print(f"正在生成第 {b+1}/{num_batches} 批...")
        
        start_token = torch.full((current_batch_size, 1), 127, dtype=torch.long, device=device)
        
       
        batch_gen = model.generate(start_token, max_new_tokens=total_len - 1, temperature=1.0, top_k=200)
        
        all_generated_tokens.append(batch_gen.cpu())
        torch.cuda.empty_cache()

generated = torch.cat(all_generated_tokens, dim=0)

print("生成完毕，正在构建并放大拼图...")

batch_images = generated[:, :total_len].reshape(total_samples, img_size, img_size, 3)

batch_images_torch = batch_images.permute(0, 3, 1, 2).float() / 255.0

grid_tensor = vutils.make_grid(batch_images_torch, nrow=8, padding=2, normalize=False)

grid_np = grid_tensor.permute(1, 2, 0).numpy()
grid_np = (grid_np * 255).astype(np.uint8)

full_grid_img = Image.fromarray(grid_np)

#放大
new_size = (full_grid_img.width * scale_factor, full_grid_img.height * scale_factor)

full_grid_img = full_grid_img.resize(new_size, resample=Image.NEAREST)

#保存
grid_filename = os.path.join(generation_output_dir, f'Grid_16x16_Scaled_{scale_factor}x.png')
full_grid_img.save(grid_filename)

print(f"✅ 放大版拼图已保存: {grid_filename}")
print(f"最终图片尺寸: {full_grid_img.size}")
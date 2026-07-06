import argparse
import os
from datetime import datetime

import numpy as np
import torch
import torchvision.utils as vutils
from PIL import Image

from model import GPTConfig, GPT


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sample images from the fixed CIFAR-10 LLaMA-style model.")
    parser.add_argument("--out_dir", default="out-cifar-llama-fixed")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output_dir", default="generated_images_fixed")
    parser.add_argument("--total_samples", type=int, default=64)
    parser.add_argument("--mini_batch_size", type=int, default=4)
    parser.add_argument("--img_size", type=int, default=16)
    parser.add_argument("--bos_token", type=int, default=256)
    parser.add_argument("--scale_factor", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def load_model(ckpt_path, device, bos_token):
    checkpoint = torch.load(ckpt_path, map_location=device)
    model_args = checkpoint['model_args']
    if model_args.get('vocab_size') != bos_token + 1:
        raise ValueError(
            f"{ckpt_path} does not look like a fixed checkpoint. "
            f"Expected vocab_size={bos_token + 1}, got {model_args.get('vocab_size')}. "
            "Use sample_image.py for legacy checkpoints.")

    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)

    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, _ in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    ckpt_path = args.checkpoint or os.path.join(args.out_dir, 'ckpt.pt')
    model = load_model(ckpt_path, device, args.bos_token)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    generation_output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(generation_output_dir, exist_ok=True)
    print(f"Fixed samples will be saved to: {generation_output_dir}")

    image_tokens = args.img_size * args.img_size * 3
    all_generated_tokens = []
    num_batches = (args.total_samples + args.mini_batch_size - 1) // args.mini_batch_size

    print(f"Generating {args.total_samples} fixed-pipeline {args.img_size}x{args.img_size} images...")
    with torch.no_grad():
        for b in range(num_batches):
            start_idx = b * args.mini_batch_size
            end_idx = min(start_idx + args.mini_batch_size, args.total_samples)
            current_batch_size = end_idx - start_idx
            print(f"Generating batch {b + 1}/{num_batches}...")

            start_token = torch.full(
                (current_batch_size, 1),
                args.bos_token,
                dtype=torch.long,
                device=device,
            )
            batch_gen = model.generate(
                start_token,
                max_new_tokens=image_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            pixels = batch_gen[:, 1:]
            all_generated_tokens.append(pixels.cpu())
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    generated = torch.cat(all_generated_tokens, dim=0)
    invalid = (generated > 255).sum().item()
    if invalid:
        print(f"Warning: {invalid} generated tokens were outside pixel range and will be clipped.")
    generated = generated.clamp(0, 255)

    batch_images = generated.reshape(args.total_samples, args.img_size, args.img_size, 3)
    batch_images_torch = batch_images.permute(0, 3, 1, 2).float() / 255.0
    nrow = int(args.total_samples ** 0.5)
    grid_tensor = vutils.make_grid(batch_images_torch, nrow=nrow, padding=2, normalize=False)

    grid_np = grid_tensor.permute(1, 2, 0).numpy()
    grid_np = (grid_np * 255).astype(np.uint8)
    full_grid_img = Image.fromarray(grid_np)

    new_size = (
        full_grid_img.width * args.scale_factor,
        full_grid_img.height * args.scale_factor,
    )
    full_grid_img = full_grid_img.resize(new_size, resample=Image.NEAREST)

    grid_filename = os.path.join(
        generation_output_dir,
        f'Grid_{args.img_size}x{args.img_size}_Fixed_Scaled_{args.scale_factor}x.png',
    )
    full_grid_img.save(grid_filename)

    print(f"Fixed grid saved: {grid_filename}")
    print(f"Final image size: {full_grid_img.size}")


if __name__ == '__main__':
    main()

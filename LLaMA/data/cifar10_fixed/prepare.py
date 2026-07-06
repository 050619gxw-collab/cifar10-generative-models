import os
import pickle

import numpy as np
import torch
from torchvision import datasets, transforms
from tqdm import tqdm


IMG_SIZE = 16
PIXEL_VOCAB_SIZE = 256
BOS_TOKEN = 256
VOCAB_SIZE = 257
IMAGE_TOKENS = IMG_SIZE * IMG_SIZE * 3
RECORD_LEN = IMAGE_TOKENS + 1


def process(dataset):
    records = np.empty((len(dataset), RECORD_LEN), dtype=np.uint16)
    for i, (img, _) in enumerate(tqdm(dataset, desc="Processing")):
        img = (img * 255).to(torch.uint8)
        img = img.permute(1, 2, 0)  # [H, W, C]
        flat_img = img.flatten().numpy().astype(np.uint16)
        records[i, 0] = BOS_TOKEN
        records[i, 1:] = flat_img
    return records


def prepare():
    print(f"Preparing fixed CIFAR-10 records ({IMG_SIZE}x{IMG_SIZE}, BOS={BOS_TOKEN})...")

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    data_root = os.path.join(os.path.dirname(__file__), "..", "_raw")
    train_dataset = datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=transform)
    val_dataset = datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=transform)

    train_data = process(train_dataset)
    val_data = process(val_dataset)

    curr_dir = os.path.dirname(__file__)
    print(f"Writing fixed binary files to {curr_dir}...")
    train_data.tofile(os.path.join(curr_dir, 'train.bin'))
    val_data.tofile(os.path.join(curr_dir, 'val.bin'))

    meta = {
        'data_format': 'image_bos',
        'img_size': IMG_SIZE,
        'bos_token': BOS_TOKEN,
        'pixel_vocab_size': PIXEL_VOCAB_SIZE,
        'vocab_size': VOCAB_SIZE,
        'image_tokens': IMAGE_TOKENS,
        'record_len': RECORD_LEN,
        'itos': {i: str(i) for i in range(VOCAB_SIZE)},
        'stoi': {str(i): i for i in range(VOCAB_SIZE)},
    }
    with open(os.path.join(curr_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)

    print("Fixed data preparation complete.")
    print(f"Each record has {RECORD_LEN} tokens: [BOS, p0, ..., p{IMAGE_TOKENS - 1}]")


if __name__ == '__main__':
    prepare()


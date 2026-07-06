import os
import pickle
import numpy as np
import torch
from torchvision import datasets, transforms
from tqdm import tqdm

# 16x16 = 768 block_size
IMG_SIZE = 16 

def prepare():
    print(f"正在下载并处理 CIFAR-10 (目标尺寸: {IMG_SIZE}x{IMG_SIZE})...")
    
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])
    
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    val_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    def process(dataset):
        data_list = []
        for img, _ in tqdm(dataset, desc="Processing"):
            img = (img * 255).to(torch.uint8)
            img = img.permute(1, 2, 0) # [H, W, C]
            flat_img = img.flatten().numpy()
            data_list.append(flat_img)
        return np.concatenate(data_list)

    train_data = process(train_dataset)
    val_data = process(val_dataset)
    
    # 获取当前脚本所在目录
    curr_dir = os.path.dirname(__file__)
    
    print(f"Writing binary files to {curr_dir}...")
    train_data.astype(np.uint16).tofile(os.path.join(curr_dir, 'train.bin'))
    val_data.astype(np.uint16).tofile(os.path.join(curr_dir, 'val.bin'))

    meta = {
        'vocab_size': 256,
        'itos': {i: str(i) for i in range(256)},
        'stoi': {str(i): i for i in range(256)},
    }
    with open(os.path.join(curr_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    
    print("数据准备完成！")

if __name__ == '__main__':
    prepare()
# CIFAR-10 双路线图像生成复现项目

这个仓库整理了我在 CIFAR-10 上复现和对比两类图像生成模型的代码：

- **UNet-DDPM 扩散模型**：从高斯噪声逐步去噪生成 32x32 图像。
- **LLaMA-style 自回归模型**：把 16x16 RGB 图像展开为像素 token 序列进行自回归生成。

当前版本是目前基于我原有的一个考核项目的展示版：保留原有 `Unet/` 和 `LLaMA/` 目录结构，补充项目文档、运行脚本、精选结果图，以及下一步改进方向。

## 当前完成内容

- 在 RTX 4060 Laptop GPU 8GB 上完成 UNet-DDPM 训练与采样。
- 基于 nanoGPT 改写出 LLaMA 风格自回归图像生成模型。
- 保存了三份最终实验报告，位于 `reports/`。
- 整理了少量代表性生成结果，位于 `assets/samples/`。
- 编写 PowerShell 运行脚本，位于 `scripts/`。

## 目录结构

```text
.
├── Unet/                       # UNet-DDPM 复现代码
├── LLaMA/                      # LLaMA-style 自回归模型复现代码
├── assets/samples/             # 精选生成图
├── reports/                    # 三份最终实验报告
├── scripts/                    # 常用运行脚本
├── README.md
├── requirements.txt
└── .gitignore
```

## 生成结果

| 模型 | 示例 |
| --- | --- |
| UNet-DDPM | `assets/samples/unet_ddpm_step39500.png` |
| LLaMA-style AR | `assets/samples/llama_ar_16x16_grid.png` |

## 快速运行

安装依赖：

```powershell
pip install -r requirements.txt
```

训练 UNet-DDPM：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_unet.ps1
```

训练 legacy LLaMA-style AR：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_llama_legacy.ps1
```

使用 legacy LLaMA checkpoint 采样：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/sample_llama_legacy.ps1
```

基础检查：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check_project.ps1
```

## 改进方向

当前 LLaMA 目录保留的是 legacy pipeline：它把所有图片像素拼成连续流并随机截取训练窗口，可能跨越图片边界；采样时也使用像素值 `127` 作为起始 token。这个设定可以展示原始复现过程，但不是最严谨的图像自回归数据格式。

后续版本计划将 LLaMA 数据改为“一张图一个样本”，并加入专用 BOS token 后重新训练。

正如实验报告里所述，对LLaMa的实验结果不太满意，后续可能会保留原有32*32不变，去调整代码后在服务器训练。

## 参考来源

- nanoGPT: https://github.com/karpathy/nanoGPT
- minGPT: https://github.com/karpathy/minGPT
- pytorch-ddpm: https://github.com/w86763777/pytorch-ddpm
- Diffusion-Models-pytorch: https://github.com/dome272/Diffusion-Models-pytorch

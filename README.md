# CIFAR-10 双路线图像生成复现项目

这个仓库整理了我在 CIFAR-10 上复现和对比两类图像生成模型的代码：

- **UNet-DDPM 扩散模型**：从高斯噪声逐步去噪生成 32x32 图像。
- **LLaMA-style 自回归模型**：把 16x16 RGB 图像展开为像素 token 序列进行自回归生成。

当前版本是一个最小可展示版：保留原有 `Unet/` 和 `LLaMA/` 目录结构，补充项目文档、运行脚本、精选结果图，并修复 UNet 训练和采样中的几个关键稳定性问题。

## 当前完成内容

- 在 RTX 4060 Laptop GPU 8GB 上完成 UNet-DDPM 训练与采样。
- 基于 nanoGPT 改写出 LLaMA 风格自回归图像生成模型。
- 保存了三份最终实验报告，位于 `reports/`。
- 整理了少量代表性生成结果，位于 `assets/samples/`。
- 编写 PowerShell 运行脚本，位于 `scripts/`。
- 标注了当前 LLaMA legacy pipeline 的局限，位于 `docs/llama_legacy_pipeline.md`。
- 新增完全隔离的 LLaMA fixed pipeline，用于按图对齐训练和专用 BOS token 重训。

## 目录结构

```text
.
├── Unet/                       # UNet-DDPM 复现代码
├── LLaMA/                      # LLaMA-style 自回归模型复现代码
├── assets/samples/             # 精选生成图
├── reports/                    # 三份最终实验报告
├── scripts/                    # 常用运行脚本
├── docs/                       # 设计文档和实验说明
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

训练 fixed LLaMA-style AR：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train_llama_fixed.ps1
```

使用 fixed LLaMA checkpoint 采样：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/sample_llama_fixed.ps1
```

基础检查：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/check_project.ps1
```

## 我的改进

- 将原始复现代码整理成独立 Git 项目。
- 建立 `.gitignore`，避免提交数据集、日志、checkpoint 和压缩包。
- 修复 UNet 扩散采样器 `mean_type` 断言中的字符串拼接错误。
- 修复 UNet 采样时 EMA 模型未进入 evaluation 模式的问题。
- 修复 UNet 训练目录重复运行时报错的问题。
- 增加 UNet 训练结束后的最终 checkpoint 保存。
- 将 UNet 设备选择改为自动使用 CUDA 或 CPU。
- 整理 LLaMA legacy pipeline 的运行脚本和已知限制。
- 新增 LLaMA fixed pipeline，并与 legacy pipeline 在数据目录、训练脚本、输出目录和采样脚本上完全隔离。
- fixed pipeline 使用“一张图一个样本”的数据组织方式和专用 BOS token，避免图片边界混乱和起始 token 与像素值冲突。

## 当前局限

当前 LLaMA 目录同时保留两条彼此隔离的 pipeline：

- legacy pipeline：对应已有 checkpoint 和结果图，保留最初复现路径。它把所有图片像素拼成连续流并随机截取训练窗口，可能跨越图片边界；采样时也使用像素值 `127` 作为起始 token。
- fixed pipeline：新增改进路径，使用 `LLaMA/data/cifar10_fixed/`、`train_fixed.py`、`out-cifar-llama-fixed/` 和 `sample_image_fixed.py`。它按图片构造训练样本，并使用 ID 为 `256` 的专用 BOS token。

fixed pipeline 需要重新训练，不能直接加载 legacy checkpoint。后续 README 中可以补充两条 pipeline 的训练损失和生成结果对比。

## 参考来源

- nanoGPT: https://github.com/karpathy/nanoGPT
- minGPT: https://github.com/karpathy/minGPT
- pytorch-ddpm: https://github.com/w86763777/pytorch-ddpm
- Diffusion-Models-pytorch: https://github.com/dome272/Diffusion-Models-pytorch

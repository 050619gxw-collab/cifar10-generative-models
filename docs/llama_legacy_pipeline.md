# LLaMA legacy pipeline 说明

当前 `LLaMA/` 目录保留的是最初复现阶段使用的自回归图像生成流程。它可以运行训练和采样，也保留了已有 checkpoint 对应的代码路径，但这个流程存在两个需要明确说明的实验局限。

## 1. 数据边界问题

`LLaMA/data/cifar10/prepare.py` 会把所有 CIFAR-10 图片 resize 到 16x16，再把 RGB 像素展开并拼接成一个连续的一维像素流。

训练时，`LLaMA/train.py` 从这个连续像素流中随机截取长度为 `block_size` 的窗口。因此一个训练样本可能从某一张图片的中间开始，并跨到下一张图片。这更像是在学习“连续像素流”的分布，而不是严格学习“一张完整图片从左上到右下”的生成过程。

## 2. 起始 token 问题

`LLaMA/sample_image.py` 使用像素值 `127` 作为生成起始 token。由于 `127` 本身是合法 RGB 像素值，这会让生成图像的第一个像素通道被固定为 `127`，并且模型无法区分“序列开始”和“真实像素值 127”。

更严谨的做法是新增一个专用 BOS token，例如 ID 为 `256`，并把词表大小从 `256` 改为 `257`。生成时从 BOS 开始，恢复图片前丢弃 BOS。

## 3. 为什么 v1 仍然保留 legacy 版本

这个版本保留 legacy pipeline 的原因是：

- 它对应现有 checkpoint 和已生成结果；
- 它能展示最初复现过程；
- 它便于对比后续 fixed pipeline 的改进效果；
- 直接修复 BOS 和数据边界会导致旧 checkpoint 不兼容，需要重新训练。

## 4. 已新增的 fixed pipeline

fixed pipeline 已经作为独立路径加入，不会影响 legacy checkpoint：

- 数据准备：`LLaMA/data/cifar10_fixed/prepare.py`
- 训练脚本：`LLaMA/train_fixed.py`
- 训练配置：`LLaMA/config/train_cifar_llama_fixed.py`
- 采样脚本：`LLaMA/sample_image_fixed.py`
- 输出目录：`LLaMA/out-cifar-llama-fixed/`
- 采样目录：`LLaMA/generated_images_fixed/`

fixed pipeline 的格式如下：

1. 每张图片独立构造一个训练样本。
2. 使用专用 BOS token，ID 为 `256`。
3. 输入序列为 `[BOS, p0, ..., p766]`。
4. 目标序列为 `[p0, ..., p767]`。
5. 词表大小为 `257`。
6. 需要重新训练，不能加载 legacy checkpoint。

## 5. 建议对比实验

后续可以用相同训练步数对比两条路径：

1. legacy pipeline：`train.py + config/train_cifar_llama.py`
2. fixed pipeline：`train_fixed.py + config/train_cifar_llama_fixed.py`

对比指标可以包括 validation loss、生成图观感、训练时间和采样时间。这样能清楚展示 fixed pipeline 对实验定义的修正价值。

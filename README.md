# MSD 手机屏幕缺陷分割

> 基于深度学习的多类别语义分割项目，用于手机屏幕缺陷（油污、污渍、划痕）的自动检测与分割。

---

## 目录

1. [项目概述](#1-项目概述)
2. [目录结构](#2-目录结构)
3. [环境配置](#3-环境配置)
4. [快速开始](#4-快速开始)
5. [模块说明](#5-模块说明)
6. [完整工作流](#6-完整工作流)
7. [配置调整](#7-配置调整)
8. [常见问题](#8-常见问题)
9. [Git 版本发布](#9-git-版本发布)

---

## 1. 项目概述

- **任务类型**：多类别（4 类）语义分割
- **数据规模**：训练 960 张，测试 240 张
- **分辨率**：1920 × 1080
- **评价指标**：Mean IoU（mIoU），类别级 IoU 取均值（不含 Background）
- **类别**：0-Background, 1-Oil（油污）, 2-Stain（污渍）, 3-Scratch（划痕）
- **提交格式**：CSV，每行 `test_id_class, RLE`

**模型配置**

- **模型**：DeepLabV3Plus + resnet101（`segmentation-models-pytorch`，ImageNet 预训练）
- **输入分辨率**：1536 × 864
- **损失函数**：CE + Dice + Focal 组合（`ce_dice_focal`）
- **推理模式**：滑窗（Gaussian 加权拼接）+ TTA（水平 + 垂直翻转）

**类别 RGB 映射**

| 类别 | ID | RGB |
|---|---|---|
| Background | 0 | (0, 0, 0) |
| Oil（油污） | 1 | (128, 0, 0) |
| Stain（污渍） | 2 | (0, 128, 0) |
| Scratch（划痕） | 3 | (128, 128, 0) |

---

## 2. 目录结构

```
project_root/
├── config.py                 # 全局配置（路径、超参、类别定义）
├── utils.py                  # 通用工具（种子固定、日志、checkpoint 管理）
├── data/
│   ├── __init__.py
│   ├── dataset.py            # 模块 1: 数据加载 + 预处理 + 增强
│   ├── mask_converter.py     # 模块 2: RGB 掩码 → 单通道标签
│   └── split.py              # 模块 3: 训练/验证集分层划分
├── models/
│   ├── __init__.py
│   ├── model.py              # 模块 4: 分割模型定义
│   └── loss.py               # 损失函数（CE / Dice / Focal / 组合）
├── train.py                  # 模块 5: 训练循环（Warmup / 早停 / AMP / TensorBoard）
├── inference.py              # 推理脚本（resize / 滑窗 / 全图 / 多尺度 + TTA）
├── rle.py                    # 模块 6: Mask → RLE 编码
├── evaluate.py               # 模块 7: 本地 MIoU 评估
├── submit.py                 # 生成提交 CSV + 格式验证
├── validate_local.py         # 本地验证集完整评测（推理管线对齐）
├── recover_checkpoint.py     # 紧急恢复：从损坏 checkpoint 提取权重
├── requirements.txt          # Python 依赖清单
├── MSD_手机屏幕缺陷分割_项目方案.md  # 项目执行方案（详细设计文档）
└── README.md                 # 本文件
```

**运行后自动创建**

```
outputs/
├── checkpoints/              # 模型权重保存
├── logs/                     # TensorBoard 日志
├── predictions/              # 推理结果 (.npy)
└── submissions/              # 提交 CSV 文件
```

**数据目录结构（用户自行准备）**

```
data/raw/
├── train/
│   ├── images/               # 训练图像 (.png/.jpg)
│   └── masks/                # RGB 掩码 (.png/.jpg)
└── test/
    └── images/               # 测试图像 (.png/.jpg)
```

---

## 3. 环境配置

### 3.1 Python 版本

**要求：Python 3.10 ~ 3.12**（推荐 3.10）

### 3.2 创建虚拟环境

```bash
# 使用 venv
python -m venv msd_env

# 激活环境
# Windows:
msd_env\Scripts\activate
# Linux/Mac:
source msd_env/bin/activate
```

### 3.3 安装依赖

```bash
pip install -r requirements.txt
```

> PyTorch 的 CUDA 版本需根据你的 GPU 单独安装：
>
> ```bash
> # CUDA 12.1
> pip install torch>=2.0.0 torchvision>=0.15.0 --index-url https://download.pytorch.org/whl/cu121
> ```

### 3.4 配置数据路径

编辑 `config.py` 中的路径配置，指向实际数据目录：

```python
DATA_DIR = ROOT_DIR / "data" / "raw"
TRAIN_IMAGE_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR = DATA_DIR / "train" / "masks"
TEST_IMAGE_DIR = DATA_DIR / "test" / "images"
```

---

## 4. 快速开始

### 4.1 验证各模块（推荐先执行）

```bash
# 测试 RLE 编解码
python rle.py

# 测试 MIoU 计算
python evaluate.py

# 测试模型构建
python models/model.py
```

### 4.2 训练模型

```bash
python train.py
```

可选参数：

| 参数 | 说明 | 示例 |
|---|---|---|
| `--epochs` | 覆盖训练轮数 | `--epochs 200` |
| `--batch_size` | 覆盖批次大小 | `--batch_size 4` |
| `--resume` | 从 checkpoint 恢复训练 | `--resume outputs/checkpoints/best_model.pth` |

### 4.3 监控训练

```bash
tensorboard --logdir outputs/logs
```

浏览器打开 `http://localhost:6006`。

### 4.4 推理

```bash
# 滑窗推理（默认，精度最高）
python inference.py --checkpoint outputs/checkpoints/best_model.pth

# resize 模式（快速，显存友好）
python inference.py --checkpoint outputs/checkpoints/best_model.pth --mode resize

# 全图推理（显存充足时最快）
python inference.py --checkpoint outputs/checkpoints/best_model.pth --mode full

# 禁用 TTA
python inference.py --checkpoint outputs/checkpoints/best_model.pth --no_tta
```

### 4.5 本地验证集评测

使用与实际推理完全一致的管线评测验证集，确保 MIoU 与训练日志对齐：

```bash
python validate_local.py --checkpoint outputs/checkpoints/best_model.pth --mode sliding_window
```

### 4.6 生成提交文件

```bash
python submit.py --validate
```

生成文件位于 `outputs/submissions/submission.csv`。

### 4.7 紧急恢复 checkpoint

如果 `best_model.pth` 损坏无法 `torch.load`，使用底层 ZIP 解析器恢复：

```bash
# 先修改 recover_checkpoint.py 中的 SRC/DST 路径
python recover_checkpoint.py
```

---

## 5. 模块说明

### 5.1 `config.py` — 全局配置

所有可配置项集中在此文件：

- **数据路径**：`TRAIN_IMAGE_DIR`, `TRAIN_MASK_DIR`, `TEST_IMAGE_DIR`
- **类别定义**：`CLASSES`, `COLOR_MAP`
- **图像参数**：`INPUT_WIDTH=1536`, `INPUT_HEIGHT=864`
- **训练超参**：`BATCH_SIZE=2`, `LEARNING_RATE=3e-4`, `EPOCHS=150`
- **损失函数**：`LOSS_TYPE="ce_dice_focal"`（CE:0.2 + Dice:0.5 + Focal:0.3，含 Label Smoothing 0.05）
- **模型选择**：`MODEL_NAME="DeepLabV3Plus"`, `ENCODER_NAME="resnet101"`
- **推理模式**：`INFERENCE_MODE="sliding_window"`（Gaussian 加权拼接，窗口 960×544，重叠 0.5）
- **TTA**：水平 + 垂直翻转（默认开启）
- **Finetune 参数**：`FINETUNE_LR=1e-4`, `FINETUNE_EPOCHS=80`

### 5.2 `data/dataset.py` — 数据加载与增强

- `ScreenDefectDataset`：PyTorch Dataset，自动 BGR→RGB 转换、RGB mask→标签转换
- 使用 `albumentations` 实现同步 image-mask 增强
- 增强操作：随机裁剪、水平/垂直翻转、90°旋转、亮度对比度抖动、网格畸变
- `build_dataloaders()`：一键构建 train/val DataLoader
- `visualize_sample()`：可视化 image-mask 叠加图

### 5.3 `data/mask_converter.py` — RGB 掩码转换

- `rgb_to_mask()`：RGB 三通道标注图 → 单通道类别 ID 图（向量化实现）
- `mask_to_rgb()`：反向转换（可视化用）
- `get_class_pixel_counts()`：各类别像素统计
- `verify_conversion()`：RLE encode→decode 往返一致性验证

### 5.4 `data/split.py` — 数据集划分

- 使用 `StratifiedShuffleSplit` 基于类别像素占比分层划分
- 80/20 比例，固定随机种子
- `print_split_statistics()`：打印 train/val 各类别像素分布

### 5.5 `models/model.py` — 分割模型

- 基于 `segmentation-models-pytorch` 库
- 支持架构：U-Net, DeepLabV3+, FPN, Linknet, PSPNet, PAN, MAnet
- 支持 backbone：resnet50/101、efficientnet-b3 等（ImageNet 预训练）
- 可选 SegFormer（需 `transformers` 库）
- `count_parameters()` / `print_model_info()`：模型信息打印
- _默认：DeepLabV3Plus + resnet101，约 60M 参数_

### 5.6 `models/loss.py` — 损失函数

- `DiceLoss`：多类 Dice Loss
- `FocalLoss`：Focal Loss（α 类别权重，γ=1.0，缓解类别不平衡）
- `CombinedLoss`：自由组合 CE + Dice + Focal（当前默认 CE:0.2 + Dice:0.5 + Focal:0.3）
- `build_loss()`：根据 `config.LOSS_TYPE` 自动构建

### 5.7 `rle.py` — RLE 编码

- `mask_to_rle()`：二值 mask → RLE 字符串（1-indexed, row-major）
- `rle_to_mask()`：反向解码
- `rle_encode_decode_test()`：编解码往返一致性检查
- `masks_to_rle_batch()`：多类别 mask 批量转 RLE
- 内置完整单元测试（`python rle.py` 可验证）

### 5.8 `evaluate.py` — MIoU 评估

- `compute_confusion_matrix()`：混淆矩阵（高效 bincount 实现）
- `compute_iou_per_class()`：各类别 IoU + MIoU
- `evaluate_single()` / `evaluate_dataset()`：单张/数据集级别评估
- `print_evaluation_report()`：格式化报告
- 内置单元测试（完全一致 → MIoU=1.0，完全不重叠 → 0.0）

### 5.9 `train.py` — 训练循环

- 分层数据集划分（80/20）
- AdamW + CosineAnnealingLR + Linear Warmup（5 epoch）
- 自动混合精度训练（AMP）
- 梯度裁剪（norm=1.0）
- TensorBoard 日志（loss、MIoU、各类别 IoU、学习率）
- 每 epoch 全分辨率对齐验证（`validate_align`，可选滑窗推理）
- 早停（patience=25）
- 原子写入保存 checkpoint + 断点续训

### 5.10 `inference.py` — 推理

四种推理策略，通过 `config.INFERENCE_MODE` 或 `--mode` 切换：

| 模式 | 说明 | 适用场景 |
|---|---|---|
| `resize` | 缩放 → 推理 → 还原 | 显存不足，快速 |
| `sliding_window` | 滑窗 + Gaussian 加权拼接 | **默认**，精度最高 |
| `full` | 原图直接推理 | 显存充足，最快 |
| `multiscale` | 多尺度融合（0.75× / 1.0× / 1.25×） | 追求极限分数 |

TTA：水平翻转 + 垂直翻转（3 路增强，可配置）。

### 5.11 `submit.py` — 提交生成

- 加载预测 `.npy` → 逐类别 RLE 编码 → CSV
- `--validate` 自动检查格式（列名、NaN、行数、后缀）

### 5.12 `validate_local.py` — 本地验证集评测

- 使用与实际推理完全一致的管线（`predict_single`）在验证集上跑完整评测
- 输出各类别 IoU、Global MIoU、Per-image MIoU 统计
- 与 checkpoint 中训练时记录的 MIoU 对比，诊断推理管线与训练验证是否一致

### 5.13 `recover_checkpoint.py` — checkpoint 紧急恢复

- 当 `torch.load` 因 ZIP 损坏失败时，绕过 PyTorch 解析器
- 使用 Python `zipfile` + 自定义 `pickle.Unpickler` 直接读取 tensor 存储
- 恢复后重新保存为干净的 checkpoint

---

## 6. 完整工作流

```bash
# 1. 安装环境
python -m venv msd_env && msd_env\Scripts\activate
pip install -r requirements.txt

# 2. 配置数据路径（编辑 config.py）

# 3. 验证模块
python rle.py
python evaluate.py

# 4. 训练
python train.py

# 5. 监控
tensorboard --logdir outputs/logs

# 6. 本地验证（确认推理管线 MIoU）
python validate_local.py --checkpoint outputs/checkpoints/best_model.pth

# 7. 推理
python inference.py --checkpoint outputs/checkpoints/best_model.pth

# 8. 生成提交
python submit.py --validate
```

---

## 7. 配置调整

### 更换模型

```python
MODEL_NAME = "Unet"
ENCODER_NAME = "resnet50"        # 更轻量
# 或
ENCODER_NAME = "efficientnet-b3" # 更大 backbone（需联网下载权重）
```

### 调整损失函数

```python
LOSS_TYPE = "ce"                # 纯 CrossEntropy
LOSS_TYPE = "dice"              # 纯 Dice
LOSS_TYPE = "focal"             # 纯 Focal
LOSS_TYPE = "ce_dice_focal"     # 三合一（当前默认）
```

### 调整输入尺寸

```python
INPUT_WIDTH = 1024              # 降低以节省显存
INPUT_HEIGHT = 576
```

### 调整推理策略

```python
INFERENCE_MODE = "resize"       # 快速
INFERENCE_MODE = "sliding_window"  # 更精确（默认）
SLIDING_WINDOW_SIZE = (960, 544)
SLIDING_WINDOW_OVERLAP = 0.5
```

### 显存优化

- 减小 `BATCH_SIZE`（如 1）
- 减小 `INPUT_WIDTH` / `INPUT_HEIGHT`
- 使用更轻量的 encoder（`resnet34`）
- 推理时改用 `resize` 模式

---

## 8. 常见问题

**Q: 训练时 OOM（显存不足）？**

1. 减小 `BATCH_SIZE`（config.py）
2. 减小 `INPUT_WIDTH/HEIGHT`（如 1024×576）
3. 换用更小的 encoder（`resnet34`）
4. 推理时使用 `resize` 模式

**Q: MIoU 不提升？**

1. 增大训练轮数 `EPOCHS`
2. 尝试更强的数据增强
3. 换用更大的 backbone（`efficientnet-b3`）
4. 调整损失组合权重（`CE_WEIGHT` / `DICE_WEIGHT` / `FOCAL_WEIGHT`）
5. 使用 TTA + 多尺度推理

**Q: RLE 格式验证不通过？**

运行 `python rle.py` 进行单元测试，确保编解码 100% 一致。

**Q: checkpoint 损坏无法加载？**

使用 `recover_checkpoint.py`（先修改其中的 SRC/DST 路径），跳过 PyTorch 解析器直接从 ZIP 读取权重。

**Q: 训练日志的 MIoU 与 `validate_local.py` 的 MIoU 不一致？**

确保 `config.VAL_INFERENCE_MODE` 与推理模式一致（推荐 `"sliding_window"`），这样训练时验证的 MIoU 才能直接反映实际提交得分趋势。

**Q: 如何查看训练日志？**

`tensorboard --logdir outputs/logs`，浏览器查看 loss 曲线和 MIoU 变化。

**Q: 如何恢复中断的训练？**

`python train.py --resume outputs/checkpoints/best_model.pth`

**Q: 如何 finetune？**

在 `config.py` 底部设置 `FINETUNE_LR` 和 `FINETUNE_EPOCHS`，然后用 `--resume` 加载已有 checkpoint 继续训练（train.py 内 `WarmupScheduler` 会在 resume 时自动调低初始 lr 从 0 开始 warmup，与 `FINETUNE_LR` 配合使用）。

---

## 9. Git 版本发布

以下是将项目通过 Git 发布让其他人获取的完整步骤。

### 9.1 初始化 Git 仓库

在项目根目录打开终端：

```bash
cd C:\Users\26228\Desktop\msd
git init
```

### 9.2 创建 `.gitignore`

在项目根目录创建 `.gitignore` 文件，排除不应提交的内容：

```gitignore
# Python
__pycache__/
*.py[cod]
*.so
*.egg-info/

# 虚拟环境
msd_env/
venv/
.venv/

# 输出产物（权重、日志、预测、提交文件）
outputs/
submissions/

# 数据（通常不随代码分发）
data/raw/

# IDE
.vscode/
.idea/

# Jupyter
.ipynb_checkpoints/

# 系统文件
.DS_Store
Thumbs.db
```

> 如需分享训练好的模型权重，可将特定的 `.pth` 文件从忽略列表中移除，或使用 Git LFS 管理大文件（见 9.6 节）。

### 9.3 首次提交

```bash
git add .
git commit -m "初始提交：MSD 手机屏幕缺陷分割项目"
```

### 9.4 推送到远程仓库

**方式 A：GitHub（推荐）**

1. 在 [github.com](https://github.com) 创建新仓库（不要勾选 "Add a README file"）
2. 关联远程仓库并推送：

```bash
git remote add origin https://github.com/你的用户名/msd-screen-defect.git
git branch -M main
git push -u origin main
```

**方式 B：Gitee（国内速度更快）**

1. 在 [gitee.com](https://gitee.com) 创建新仓库
2. 推送方式同上，将 URL 换为 Gitee 地址即可。

### 9.5 别人如何获取并使用项目

对方拿到项目后，按以下步骤操作：

```bash
# 1. 克隆代码
git clone https://github.com/你的用户名/msd-screen-defect.git
cd msd-screen-defect

# 2. 安装环境
python -m venv msd_env
msd_env\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. 放置模型权重文件（你直接传给他）
#    把 best_model.pth 放到 outputs/checkpoints/ 目录下
#    如果 outputs/checkpoints/ 不存在，手动创建即可：
mkdir outputs\checkpoints
#    然后把 best_model.pth 复制进去
```

之后按照 [快速开始](#4-快速开始) 中的推理 / 验证 / 提交步骤操作即可。

### 9.6 权重文件如何传递

训练好的 `.pth` 文件通常超过 100MB，已被 `.gitignore` 排除，**不会**随 `git push` 上传。

你作为发布者，直接把权重文件通过任意方式传给对方：

- U 盘拷贝
- 微信 / QQ 发送
- 百度网盘 / 阿里云盘分享链接
- 邮箱附件（如果不超过邮箱限制）

对方收到后，放到 `outputs/checkpoints/best_model.pth` 即可。目录不存在就手动创建 `outputs/checkpoints/`。

### 9.7 打 Tag 发布版本

训练完成后，建议打 tag 标记版本：

```bash
git tag -a v1.0 -m "初始版本：DeepLabV3Plus+resnet101, MIoU=X.XX"
git push origin v1.0
```

GitHub / Gitee 上会自动生成 Release 页面，可在此附上权重文件下载链接和变更说明。

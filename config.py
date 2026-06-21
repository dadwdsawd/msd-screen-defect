"""
全局配置文件 —— MSD 手机屏幕缺陷分割
包含路径、超参、类别定义等所有可配置项。

优化版本 (v2)：针对 0.31 MIoU 的全面调优
- 输入分辨率 1024×576 → 1536×864
- U-Net → DeepLabV3Plus + EfficientNet-b3
- ce_dice → ce_dice_focal
- lr 1e-4 → 3e-4, epochs 100 → 150
- 推理模式 resize → sliding_window
"""

import os
from pathlib import Path

# ============================================================
# 项目根目录
# ============================================================
ROOT_DIR = Path(__file__).resolve().parent

# ============================================================
# 数据路径（请按实际数据存放位置修改）
# ============================================================
DATA_DIR = ROOT_DIR / "data" / "raw"
TRAIN_IMAGE_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR = DATA_DIR / "train" / "masks"
TEST_IMAGE_DIR = DATA_DIR / "test" / "images"

# 输出目录
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
PREDICTION_DIR = OUTPUT_DIR / "predictions"

# 自动创建输出目录
for d in [CHECKPOINT_DIR, LOG_DIR, SUBMISSION_DIR, PREDICTION_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# 类别定义
# ============================================================
CLASSES = ["Background", "Oil", "Stain", "Scratch"]
NUM_CLASSES = len(CLASSES)  # 4

# RGB → ID 映射表
COLOR_MAP = {
    0: (0, 0, 0),         # Background
    1: (128, 0, 0),       # Oil（油污）
    2: (0, 128, 0),       # Stain（污渍）
    3: (128, 128, 0),     # Scratch（划痕）
}

# 用于评估的类别 ID（不含 background）
EVAL_CLASS_IDS = [1, 2, 3]

# ============================================================
# 图像参数
# ============================================================
ORIGINAL_WIDTH = 1920
ORIGINAL_HEIGHT = 1080

# 模型输入尺寸 — 提升到 1536×864 以保留更多缺陷细节
# 原 1024×576 对划痕类小缺陷丢失严重
INPUT_WIDTH = 1536
INPUT_HEIGHT = 864

# 归一化参数（ImageNet 均值/标准差）
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ============================================================
# 数据集划分
# ============================================================
VAL_RATIO = 0.2           # 验证集比例
RANDOM_SEED = 42          # 固定随机种子

# ============================================================
# 数据增强
# ============================================================
AUGMENTATION = {
    "random_crop": True,
    "crop_height": INPUT_HEIGHT,
    "crop_width": INPUT_WIDTH,
    "horizontal_flip": 0.5,
    "vertical_flip": 0.3,
    "rotation_90": True,
    "brightness_contrast": 0.3,
    "hue_saturation": 0.2,
    "grid_distortion": 0.2,
    "crop_scale": (0.5, 1.0),            # 放宽裁剪 scale 下限，让模型在训练中接触小缺陷
}

# ============================================================
# DataLoader
# ============================================================
# batch_size 降低以换取更高分辨率输入
BATCH_SIZE = 2
NUM_WORKERS = 4            # 数据加载线程数
PIN_MEMORY = True

# ============================================================
# 模型参数 — 升级为 DeepLabV3Plus + EfficientNet-b3
# ============================================================
MODEL_NAME = "DeepLabV3Plus"                # U-Net → DeepLabV3Plus（ASPP 多尺度上下文）
ENCODER_NAME = "resnet101"                  # EfficientNet-b3 需要联网下载权重，改为 resnet101（本地缓存）
ENCODER_WEIGHTS = "imagenet"                 # 预训练权重
IN_CHANNELS = 3
ACTIVATION = None                            # 输出层不激活（CrossEntropyLoss 自带 softmax）

# ============================================================
# 训练超参
# ============================================================
EPOCHS = 150
LEARNING_RATE = 3e-4                         # 从 1e-4 提高
WEIGHT_DECAY = 1e-4
OPTIMIZER = "AdamW"

# 学习率调度
LR_SCHEDULER = "CosineAnnealingLR"
LR_T_MAX = EPOCHS                            # CosineAnnealingLR 周期
LR_MIN = 1e-6
WARMUP_EPOCHS = 5                            # 从 3 加长到 5

# 损失函数 — ce_dice → ce_dice_focal（缓解类别不平衡）
LOSS_TYPE = "ce_dice_focal"
CE_WEIGHT = 0.2                              # CE 权重进一步降低，给 Dice 让位
DICE_WEIGHT = 0.5                            # Dice 权重提升（天然忽略背景，专注缺陷重叠度）
FOCAL_WEIGHT = 0.3                           # Focal Loss 权重（缓解类别不平衡）
LABEL_SMOOTHING = 0.05                       # 防止对背景过拟合

# Focal Loss 调参
FOCAL_GAMMA = 1.0                            # 从 2.0 降低，减少对低置信度预测的压制
FOCAL_ALPHA = [0.1, 2.0, 2.0, 3.0]          # 类别权重: [背景, Oil, Stain, Scratch]；划痕权重提到 3.0

# ============================================================
# 训练控制
# ============================================================
EARLY_STOPPING_PATIENCE = 25                 # 从 15 放宽（更高分辨率收敛需要更多 epoch）
SAVE_BEST_ONLY = True                        # 仅保存最佳模型
GRADIENT_CLIP_NORM = 1.0                     # 梯度裁剪
AMP_ENABLED = True                           # 自动混合精度训练

# 训练时验证——对齐推理管线
# 设为 "sliding_window" 时，训练中验证用滑窗推理在全分辨率评估，
# 使 val MIoU 能直接反映实际提交得分趋势（避免选错 checkpoint）。
# 缺点：每 epoch 验证较慢。追求分数时建议开启。
VAL_INFERENCE_MODE = "sliding_window"        # "resize" | "sliding_window" | None（跟随 INFERENCE_MODE）

# ============================================================
# ============================================================
# Finetune 参数（基于预训练 checkpoint 继续训练）
# ============================================================
FINETUNE_LR = 1e-4                           # 比初始训练低的学习率
FINETUNE_EPOCHS = 80                         # finetune 训练轮数（早停会自动终止）

# ============================================================
# 推理参数
# ============================================================
INFERENCE_MODE = "sliding_window"            # resize / sliding_window / full / multiscale
SLIDING_WINDOW_SIZE = (960, 544)             # 滑窗尺寸（高 544 = 34 × 16，满足 DeepLabV3Plus 整除要求）
SLIDING_WINDOW_OVERLAP = 0.5                 # 从 0.3 提高到 0.5：更平滑的窗口过渡，减少拼接伪影
SLIDING_WINDOW_GAUSSIAN_WEIGHT = True        # Gaussian 加权替代平坦平均（消除边界伪影）
TTA_ENABLED = True                           # 测试时增强（水平翻转）
TTA_VERTICAL_FLIP = True                     # 垂直翻转 TTA（从 2→3 路增强）

# 多尺度推理
MULTI_SCALE_TTA = False                      # 是否启用多尺度推理（速度慢但分数高）
MULTI_SCALE_FACTORS = [0.75, 1.0, 1.25]      # 多尺度缩放因子
MULTI_SCALE_BASE_MODE = "sliding_window"     # 多尺度下每个尺度的推理模式

# ============================================================
# 设备
# ============================================================
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

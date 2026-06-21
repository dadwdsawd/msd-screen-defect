"""
模块 1: 数据加载与预处理
读取图像与掩码，应用数据增强，输出模型可用的 tensor。
"""

from pathlib import Path
from typing import Tuple, Optional, List, Dict

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

import config
from data.mask_converter import rgb_to_mask
from utils import imread


# ============================================================
# 数据增强定义
# ============================================================
def get_train_augmentations() -> A.Compose:
    """训练阶段的数据增强（同步应用于 image 和 mask）。"""
    return A.Compose(
        [
            # 随机 90° 旋转（放在 crop 之前，避免旋转 90° 后尺寸不一致）
            A.RandomRotate90(p=config.AUGMENTATION.get("rotation_90", 0.5)),
            # 缩放 + 随机裁剪（同步变换 image 和 mask）；scale 下限从 0.5 提到 0.75，避免小缺陷被裁掉
            A.RandomResizedCrop(
                size=(config.AUGMENTATION["crop_height"], config.AUGMENTATION["crop_width"]),
                scale=config.AUGMENTATION.get("crop_scale", (0.5, 1.0)),
                ratio=(16 / 9 - 0.1, 16 / 9 + 0.1),
                p=1.0,
            ),
            # 随机水平/垂直翻转
            A.HorizontalFlip(p=config.AUGMENTATION["horizontal_flip"]),
            A.VerticalFlip(p=config.AUGMENTATION["vertical_flip"]),
            # 像素变换（仅应用于 image，mask 不变）
            A.RandomBrightnessContrast(
                brightness_limit=config.AUGMENTATION["brightness_contrast"],
                contrast_limit=config.AUGMENTATION["brightness_contrast"],
                p=0.5,
            ),
            A.HueSaturationValue(
                hue_shift_limit=int(config.AUGMENTATION["hue_saturation"] * 50),
                sat_shift_limit=int(config.AUGMENTATION["hue_saturation"] * 50),
                val_shift_limit=int(config.AUGMENTATION["hue_saturation"] * 50),
                p=0.5,
            ),
            A.GridDistortion(
                num_steps=5,
                distort_limit=config.AUGMENTATION["grid_distortion"],
                p=0.3,
            ),
            # 新增弹性形变（模拟屏幕划痕的弯曲变化）；alpha_affine 在较新版本中已移除
            A.ElasticTransform(
                alpha=1, sigma=50, p=0.3,
            ),
            # 新增随机遮挡（模拟屏幕区域缺失/遮挡）；使用旧版兼容参数名
            A.CoarseDropout(
                max_holes=8, max_height=32, max_width=32,
                p=0.3,
            ),
            # 归一化 + 转 tensor
            A.Normalize(mean=config.MEAN, std=config.STD),
            ToTensorV2(),
        ]
    )


def get_val_augmentations() -> A.Compose:
    """验证/测试阶段的数据预处理（仅 resize + 归一化）。"""
    return A.Compose(
        [
            A.Resize(
                height=config.INPUT_HEIGHT,
                width=config.INPUT_WIDTH,
                interpolation=cv2.INTER_LINEAR,
                p=1.0,
            ),
            A.Normalize(mean=config.MEAN, std=config.STD),
            ToTensorV2(),
        ]
    )


# ============================================================
# Dataset 类
# ============================================================
class ScreenDefectDataset(Dataset):
    """
    手机屏幕缺陷分割数据集。

    Args:
        pairs: [(img_path, mask_path), ...] 路径对列表
        transform: albumentations 增强 pipeline
        is_train: 是否训练模式（决定是否将 mask 转为单通道）
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        transform: Optional[A.Compose] = None,
        is_train: bool = True,
    ):
        self.pairs = pairs
        self.transform = transform
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, mask_path = self.pairs[idx]

        # 读取图像 (BGR → RGB)
        image = imread(img_path)
        if image is None:
            raise FileNotFoundError(f"无法读取图像: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 读取 RGB mask
        mask_rgb = imread(mask_path)
        if mask_rgb is None:
            raise FileNotFoundError(f"无法读取掩码: {mask_path}")
        mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)

        # RGB mask → 单通道标签
        mask = rgb_to_mask(mask_rgb)

        # 应用增强
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"].long()  # CE loss 需要 LongTensor
        else:
            # 手动转 tensor
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).long()

        return {"image": image, "mask": mask, "img_path": img_path}


# ============================================================
# DataLoader 构建函数
# ============================================================
def build_dataloaders(
    train_pairs: List[Tuple[str, str]],
    val_pairs: List[Tuple[str, str]],
    batch_size: int = None,
    num_workers: int = None,
) -> Tuple[DataLoader, DataLoader]:
    """
    构建训练和验证 DataLoader。

    Returns:
        train_loader, val_loader
    """
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    if num_workers is None:
        num_workers = config.NUM_WORKERS

    train_dataset = ScreenDefectDataset(
        pairs=train_pairs,
        transform=get_train_augmentations(),
        is_train=True,
    )

    val_dataset = ScreenDefectDataset(
        pairs=val_pairs,
        transform=get_val_augmentations(),
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,  # 避免最后一个 batch 的 BN 问题
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        drop_last=False,
    )

    return train_loader, val_loader


# ============================================================
# 可视化验证工具
# ============================================================
def visualize_sample(dataset: Dataset, idx: int = 0, save_path: str = None):
    """
    可视化一张 image-mask 叠加图，验证增强后对应关系。

    Args:
        dataset: ScreenDefectDataset 实例
        idx: 样本索引
        save_path: 保存路径（可选）
    """
    sample = dataset[idx]
    image = sample["image"].numpy().transpose(1, 2, 0)  # CHW → HWC
    mask = sample["mask"].numpy()

    # 反归一化
    image = image * np.array(config.STD) + np.array(config.MEAN)
    image = (image * 255).clip(0, 255).astype(np.uint8)

    # mask 转 RGB 用于叠加
    mask_rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for cid, color in config.COLOR_MAP.items():
        mask_rgb[mask == cid] = color

    # 叠加：0.5 原图 + 0.5 mask
    overlay = cv2.addWeighted(image, 0.5, mask_rgb, 0.5, 0)

    if save_path:
        cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    return overlay

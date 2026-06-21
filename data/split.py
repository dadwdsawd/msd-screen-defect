"""
模块 3: 训练/验证集划分
分层划分策略，确保验证集中各类别分布与总体一致。
"""

import os
from pathlib import Path
from collections import defaultdict

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

import config
from data.mask_converter import rgb_to_mask, get_class_pixel_counts
import cv2
from utils import imread


def get_image_mask_paths() -> list:
    """扫描训练目录，返回匹配的图像-掩码路径对列表。"""
    image_dir = Path(config.TRAIN_IMAGE_DIR)
    mask_dir = Path(config.TRAIN_MASK_DIR)

    if not image_dir.exists():
        raise FileNotFoundError(f"训练图像目录不存在: {image_dir}")
    if not mask_dir.exists():
        raise FileNotFoundError(f"训练掩码目录不存在: {mask_dir}")

    image_files = sorted(
        [f for f in image_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    mask_files = sorted(
        [f for f in mask_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )

    if len(image_files) != len(mask_files):
        raise ValueError(
            f"图像({len(image_files)})与掩码({len(mask_files)})数量不匹配"
        )

    pairs = []
    for img_path, msk_path in zip(image_files, mask_files):
        pairs.append((str(img_path), str(msk_path)))

    return pairs


def compute_class_ratios(mask_path: str) -> np.ndarray:
    """
    计算单张 mask 中各类别的像素占比。

    Args:
        mask_path: RGB mask 文件路径

    Returns:
        ratios: 长度为 NUM_CLASSES 的数组，每类像素占比
    """
    rgb = imread(mask_path)
    if rgb is None:
        raise FileNotFoundError(f"无法读取掩码: {mask_path}")
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    mask = rgb_to_mask(rgb)
    counts = get_class_pixel_counts(mask)

    total = mask.size
    ratios = np.zeros(config.NUM_CLASSES, dtype=np.float32)
    for cid, cnt in counts.items():
        ratios[cid] = cnt / total

    return ratios


def stratified_split(pairs: list, val_ratio: float = None, random_seed: int = None):
    """
    基于类别占比进行分层划分。

    Args:
        pairs: [(img_path, mask_path), ...]
        val_ratio: 验证集比例，默认使用 config.VAL_RATIO
        random_seed: 随机种子，默认使用 config.RANDOM_SEED

    Returns:
        train_pairs, val_pairs
    """
    if val_ratio is None:
        val_ratio = config.VAL_RATIO
    if random_seed is None:
        random_seed = config.RANDOM_SEED

    # 计算每张图像各类别占比作为分层标签
    all_ratios = []
    for _, mask_path in pairs:
        ratios = compute_class_ratios(mask_path)
        all_ratios.append(ratios)

    # 将占比四舍五入到 2 位小数，用于分桶
    features = np.array(all_ratios)
    rounded = np.round(features, 2)

    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=random_seed
    )
    train_idx, val_idx = next(sss.split(features, np.argmax(rounded, axis=1)))

    train_pairs = [pairs[i] for i in train_idx]
    val_pairs = [pairs[i] for i in val_idx]

    return train_pairs, val_pairs


def print_split_statistics(train_pairs: list, val_pairs: list):
    """打印 train/val 各类别像素统计，用于验证分布一致性。"""
    print("\n" + "=" * 60)
    print("训练/验证集 划分统计")
    print("=" * 60)

    def aggregate(pairs_list, name):
        total_counts = defaultdict(int)
        total_pixels = 0
        for _, mask_path in pairs_list:
            rgb = imread(mask_path)
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            mask = rgb_to_mask(rgb)
            counts = get_class_pixel_counts(mask)
            for cid, cnt in counts.items():
                total_counts[cid] += cnt
            total_pixels += mask.size

        print(f"\n{name} ({len(pairs_list)} 张):")
        for cid in sorted(total_counts.keys()):
            ratio = total_counts[cid] / total_pixels * 100
            print(
                f"  类别 {cid} ({config.CLASSES[cid]}): "
                f"{total_counts[cid]:>12,} px  ({ratio:.2f}%)"
            )
        print(f"  总像素: {total_pixels:,}")

    aggregate(train_pairs, "Train")
    aggregate(val_pairs, "Val")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # 快速测试：扫描并划分
    pairs = get_image_mask_paths()
    print(f"找到 {len(pairs)} 对图像-掩码")
    train_pairs, val_pairs = stratified_split(pairs)
    print_split_statistics(train_pairs, val_pairs)
"""
模块 2: RGB 掩码转换
将 RGB 3 通道标注图转为单通道类别 ID 图。
"""

import numpy as np
import config


def rgb_to_mask(rgb_image: np.ndarray, color_map: dict = None) -> np.ndarray:
    """
    向量化映射，将 RGB mask 转为单通道类别 ID mask。

    Args:
        rgb_image: 形状 (H, W, 3) 的 RGB 图像，dtype=uint8
        color_map: {class_id: (R, G, B)} 映射表，默认使用 config.COLOR_MAP

    Returns:
        mask: 形状 (H, W) 的单通道 uint8 标签图，值域 0~3
    """
    if color_map is None:
        # 反转 config.COLOR_MAP 为 {color_tuple: class_id}
        color_map = {v: k for k, v in config.COLOR_MAP.items()}

    mask = np.zeros(rgb_image.shape[:2], dtype=np.uint8)

    for color, class_id in color_map.items():
        match = np.all(rgb_image == np.array(color, dtype=np.uint8), axis=-1)
        mask[match] = class_id

    return mask


def mask_to_rgb(mask: np.ndarray, color_map: dict = None) -> np.ndarray:
    """
    将单通道类别 ID mask 转回 RGB 可视化图像（用于可视化验证）。

    Args:
        mask: 形状 (H, W) 的单通道标签图
        color_map: {class_id: (R, G, B)} 映射表，默认使用 config.COLOR_MAP

    Returns:
        rgb: 形状 (H, W, 3) 的 RGB uint8 图像
    """
    if color_map is None:
        color_map = config.COLOR_MAP

    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in color_map.items():
        rgb[mask == class_id] = color

    return rgb


def get_class_pixel_counts(mask: np.ndarray) -> dict:
    """
    统计 mask 中各类别的像素数。

    Args:
        mask: 形状 (H, W) 的单通道标签图

    Returns:
        {class_id: pixel_count}
    """
    unique, counts = np.unique(mask, return_counts=True)
    return dict(zip(unique.tolist(), counts.tolist()))


def verify_conversion(rgb_mask: np.ndarray, single_channel_mask: np.ndarray) -> bool:
    """
    验证 RGB → ID 转换是否正确。

    依次将 single_channel_mask 转回 RGB 并与原始 RGB 逐像素比较。

    Returns:
        True 如果完全一致
    """
    reconstructed = mask_to_rgb(single_channel_mask)
    return np.array_equal(rgb_mask, reconstructed)
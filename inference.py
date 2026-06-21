"""
辅助模块: 推理
对测试集图像生成预测 mask，支持 resize / 滑窗 / 全图 / 多尺度四种推理模式。

v3 优化:
- 滑窗 Gaussian 加权拼接（消除边界伪影）
- 多尺度推理（提升对小缺陷的鲁棒性）
- TTA 扩展：水平 + 垂直翻转
"""

import os
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from tqdm import tqdm

import config
from utils import setup_logger, imread
from models.model import build_model

logger = setup_logger("MSD_Inference")


# ============================================================
# 模型加载
# ============================================================
def load_trained_model(checkpoint_path: str):
    """
    加载训练好的模型。

    Args:
        checkpoint_path: checkpoint 文件路径

    Returns:
        model: eval 模式的模型
    """
    logger.info(f"加载模型: {config.MODEL_NAME} + {config.ENCODER_NAME}")
    model = build_model()
    model = model.to(config.DEVICE)

    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if "best_miou" in checkpoint:
        logger.info(f"  该 checkpoint 的 best MIoU: {checkpoint['best_miou']:.4f}")

    model.eval()
    return model


# ============================================================
# 预处理
# ============================================================
def preprocess_image(image: np.ndarray, target_size: tuple = None) -> torch.Tensor:
    """
    预处理单张图像：resize + 归一化 → tensor。

    Args:
        image: (H, W, 3) BGR uint8 图像
        target_size: (W, H) 目标尺寸，默认 config

    Returns:
        tensor: (1, 3, H, W) 归一化后的 tensor
    """
    if target_size is None:
        target_size = (config.INPUT_WIDTH, config.INPUT_HEIGHT)

    # BGR → RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)

    # 归一化
    image = image.astype(np.float32) / 255.0
    image = (image - np.array(config.MEAN)) / np.array(config.STD)

    # HWC → CHW → BCHW
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor


# ============================================================
# 后处理
# ============================================================
def postprocess_mask(logits: torch.Tensor, original_size: tuple = None) -> np.ndarray:
    """
    将模型输出 logits 转为原始尺寸的类别 ID mask。

    Args:
        logits: (1, C, H, W) logits
        original_size: (W, H) 原始图像尺寸

    Returns:
        mask: (H_orig, W_orig) uint8 标签图
    """
    # argmax → 类别 ID
    pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Resize 回原始尺寸
    if original_size is not None:
        w, h = original_size
        pred = cv2.resize(
            pred, (w, h), interpolation=cv2.INTER_NEAREST
        )

    return pred


# ============================================================
# Gaussian 窗口权重（用于滑窗拼接，替代平坦平均）
# ============================================================
def _make_gaussian_window(win_w: int, win_h: int, sigma_scale: float = 0.25) -> np.ndarray:
    """
    生成 2D Gaussian 权重，中心权重最高，边缘递减。
    用于滑窗拼接时对每个 patch 加权，消除边界拼接伪影。

    权重形状 (win_h, win_w)，值域 (0, 1]，中心=1.0，边缘趋近于 ~exp(-8)≈3e-4。
    """
    y, x = np.mgrid[0:win_h, 0:win_w]
    cx, cy = win_w / 2.0, win_h / 2.0
    sigma_x, sigma_y = win_w * sigma_scale, win_h * sigma_scale
    g = np.exp(-((x - cx) ** 2 / (2 * sigma_x ** 2) + (y - cy) ** 2 / (2 * sigma_y ** 2)))
    return g.astype(np.float32)


# 缓存已生成的 Gaussian window（按尺寸缓存，避免重复计算）
_GAUSSIAN_WINDOW_CACHE = {}


def _get_gaussian_window(win_w: int, win_h: int) -> np.ndarray:
    key = (win_w, win_h)
    if key not in _GAUSSIAN_WINDOW_CACHE:
        _GAUSSIAN_WINDOW_CACHE[key] = _make_gaussian_window(win_w, win_h)
    return _GAUSSIAN_WINDOW_CACHE[key]


# ============================================================
# TTA: 测试时增强（v3: 水平翻转 + 垂直翻转）
# ============================================================
@torch.no_grad()
def tta_inference(model, image_tensor: torch.Tensor) -> torch.Tensor:
    """
    测试时增强推理：原图 + 水平翻转 + 垂直翻转 取平均。
    v3: 增加垂直翻转，三路 TTA 提升分割一致性。

    Args:
        model: 模型
        image_tensor: (1, 3, H, W)

    Returns:
        logits: (1, C, H, W) 平均后的 logits
    """
    use_vflip = getattr(config, 'TTA_VERTICAL_FLIP', False)

    # 原图推理
    logits = model(image_tensor)

    # 水平翻转推理
    hflipped = torch.flip(image_tensor, dims=[3])
    logits_hflip = model(hflipped)
    logits_hflip = torch.flip(logits_hflip, dims=[3])
    logits = logits + logits_hflip

    if use_vflip:
        # 垂直翻转推理
        vflipped = torch.flip(image_tensor, dims=[2])
        logits_vflip = model(vflipped)
        logits_vflip = torch.flip(logits_vflip, dims=[2])
        logits = logits + logits_vflip
        count = 3.0
    else:
        count = 2.0

    logits = logits / count
    return logits


# ============================================================
# 全图推理
# ============================================================
@torch.no_grad()
def infer_full_image(model, image: np.ndarray, use_tta: bool = True) -> np.ndarray:
    """全图推理（显存足够时使用）。"""
    tensor = preprocess_image(image).to(config.DEVICE)

    if use_tta:
        logits = tta_inference(model, tensor)
    else:
        logits = model(tensor)

    h, w = image.shape[:2]
    mask = postprocess_mask(logits, original_size=(w, h))
    return mask


# ============================================================
# 滑窗推理（v3: Gaussian 加权拼接）
# ============================================================
@torch.no_grad()
def infer_sliding_window(
    model,
    image: np.ndarray,
    window_size: tuple = None,
    overlap: float = None,
    use_tta: bool = True,
    use_gaussian: bool = None,
) -> np.ndarray:
    """
    滑窗推理（v3: Gaussian 加权拼接，消除边界伪影）。

    将大图切分为多个重叠 patch，分别推理后拼接。

    Args:
        model: 模型
        image: (H, W, 3) BGR uint8 原图
        window_size: (W, H) 窗口尺寸
        overlap: 窗口重叠比例
        use_tta: 是否使用 TTA
        use_gaussian: 是否使用 Gaussian 加权（默认从 config 读取）

    Returns:
        mask: (H, W) uint8 标签图
    """
    if window_size is None:
        window_size = config.SLIDING_WINDOW_SIZE
    if overlap is None:
        overlap = config.SLIDING_WINDOW_OVERLAP
    if use_gaussian is None:
        use_gaussian = getattr(config, 'SLIDING_WINDOW_GAUSSIAN_WEIGHT', True)

    h, w = image.shape[:2]
    win_w, win_h = window_size
    stride_w = int(win_w * (1 - overlap))
    stride_h = int(win_h * (1 - overlap))

    # 确保覆盖完整图像
    num_w = max(1, (w - win_w) // stride_w + 2)
    num_h = max(1, (h - win_h) // stride_h + 2)

    # 累加器
    logits_accum = np.zeros((config.NUM_CLASSES, h, w), dtype=np.float32)
    weight_accum = np.zeros((h, w), dtype=np.float32)

    # 预计算 Gaussian 窗口权重（仅在启用时）
    if use_gaussian:
        gauss_weight = _get_gaussian_window(win_w, win_h)

    for iy in range(num_h):
        for ix in range(num_w):
            x1 = min(ix * stride_w, w - win_w)
            y1 = min(iy * stride_h, h - win_h)
            x2 = x1 + win_w
            y2 = y1 + win_h

            crop = image[y1:y2, x1:x2]
            tensor = preprocess_image(crop, target_size=(win_w, win_h)).to(config.DEVICE)

            if use_tta:
                logits = tta_inference(model, tensor)
            else:
                logits = model(tensor)

            # 转 numpy，应用 softmax
            logits_np = logits.squeeze(0).cpu().numpy()
            logits_np = F.softmax(
                torch.from_numpy(logits_np).unsqueeze(0), dim=1
            ).squeeze(0).numpy()

            # 选择加权方式
            if use_gaussian:
                weight = gauss_weight  # (win_h, win_w)
            else:
                weight = np.ones((win_h, win_w), dtype=np.float32)

            # Resize 到 crop 尺寸（对齐分辨率）
            logits_resized = np.array([
                cv2.resize(logits_np[c], (win_w, win_h), interpolation=cv2.INTER_LINEAR)
                for c in range(config.NUM_CLASSES)
            ])

            # Gaussian 加权累加
            logits_accum[:, y1:y2, x1:x2] += logits_resized * weight[np.newaxis, ...]
            weight_accum[y1:y2, x1:x2] += weight

    # 归一化
    weight_accum = np.maximum(weight_accum, 1e-8)
    logits_avg = logits_accum / weight_accum[np.newaxis, ...]

    pred = np.argmax(logits_avg, axis=0).astype(np.uint8)
    return pred


# ============================================================
# 多尺度推理
# ============================================================
@torch.no_grad()
def infer_multiscale(
    model,
    image: np.ndarray,
    scales: tuple = None,
    mode: str = "sliding_window",
    use_tta: bool = True,
) -> np.ndarray:
    """
    多尺度推理：对原图的多个尺度分别推理，多数投票融合。

    对小缺陷（划痕、油污）特别有效：不同尺度下缺陷的响应不同，
    多尺度投票可以抑制单尺度下的假阳性，同时召回更多真阳性。

    Args:
        model: 模型
        image: (H, W, 3) BGR uint8 原图
        scales: 缩放因子列表 (默认 [0.75, 1.0, 1.25])
        mode: 每个尺度的推理模式
        use_tta: 是否使用 TTA

    Returns:
        mask: (H, W) uint8 标签图
    """
    if scales is None:
        scales = getattr(config, 'MULTI_SCALE_FACTORS', [0.75, 1.0, 1.25])

    h, w = image.shape[:2]
    # 使用累加器做多数投票（累加 one-hot 编码 → argmax = 多数投票）
    vote_accum = np.zeros((config.NUM_CLASSES, h, w), dtype=np.float32)

    for scale in scales:
        scaled_h = int(h * scale)
        scaled_w = int(w * scale)
        scaled_image = cv2.resize(image, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

        if mode == "sliding_window":
            pred_mask = infer_sliding_window(model, scaled_image, use_tta=use_tta)
        elif mode == "resize":
            pred_mask = infer_resize(model, scaled_image, use_tta=use_tta)
        else:
            pred_mask = infer_full_image(model, scaled_image, use_tta=use_tta)

        # 将预测 mask resize 回原始尺寸，累加 one-hot 投票
        pred_resized = cv2.resize(
            pred_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
        )
        for c in range(config.NUM_CLASSES):
            vote_accum[c] += (pred_resized == c).astype(np.float32)

    # 多数投票
    pred = np.argmax(vote_accum, axis=0).astype(np.uint8)
    return pred


# ============================================================
# Resize 推理
# ============================================================
@torch.no_grad()
def infer_resize(model, image: np.ndarray, use_tta: bool = True) -> np.ndarray:
    """
    Resize 推理：缩放到模型输入尺寸推理，再 resize 回原始尺寸。

    Args:
        model: 模型
        image: (H, W, 3) BGR uint8 原图
        use_tta: 是否使用 TTA

    Returns:
        mask: (H, W) uint8 标签图
    """
    tensor = preprocess_image(image).to(config.DEVICE)

    if use_tta:
        logits = tta_inference(model, tensor)
    else:
        logits = model(tensor)

    h, w = image.shape[:2]
    mask = postprocess_mask(logits, original_size=(w, h))
    return mask


DIVISOR = 16  # DeepLabV3Plus encoder 要求 H/W 能整除 16


def _pad_to_divisible(image):
    """将图像 pad 到 H/W 均能被 DIVISOR 整除，返回 (padded, orig_h, orig_w)。"""
    h, w = image.shape[:2]
    pad_h = (DIVISOR - h % DIVISOR) % DIVISOR
    pad_w = (DIVISOR - w % DIVISOR) % DIVISOR
    if pad_h == 0 and pad_w == 0:
        return image, 0, 0
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return padded, h, w


def _crop_to_original(mask, orig_h, orig_w):
    """将预测 mask 裁切回原始尺寸。"""
    return mask[:orig_h, :orig_w]


# ============================================================
# 统一推理接口（v3: 支持多尺度）
# ============================================================
def predict_single(model, image, mode=None, use_tta=None):
    """
    单张图像推理统一接口。

    v3: 新增 mode="multiscale" 多尺度推理。

    Args:
        model: 模型
        image: (H, W, 3) BGR uint8 原图
        mode: "resize" | "sliding_window" | "full" | "multiscale"
        use_tta: 是否使用 TTA

    Returns:
        mask: (H, W) uint8 标签图
    """
    if mode is None:
        mode = config.INFERENCE_MODE
    if use_tta is None:
        use_tta = config.TTA_ENABLED

    # 多尺度模式：不需要 pad_to_divisible（内部各尺度自行处理）
    if mode == "multiscale":
        return infer_multiscale(
            model, image,
            mode=getattr(config, 'MULTI_SCALE_BASE_MODE', 'sliding_window'),
            use_tta=use_tta,
        )

    padded, orig_h, orig_w = _pad_to_divisible(image)

    if mode == "full":
        mask = infer_full_image(model, padded, use_tta=use_tta)
    elif mode == "sliding_window":
        mask = infer_sliding_window(model, padded, use_tta=use_tta)
    elif mode == "resize":
        mask = infer_resize(model, padded, use_tta=use_tta)
    else:
        raise ValueError(f"不支持的推理模式: {mode}。可选: resize, sliding_window, full, multiscale")

    if orig_h > 0 or orig_w > 0:
        mask = _crop_to_original(mask, orig_h, orig_w)
    return mask


# ============================================================
# 批量推理
# ============================================================
def predict_test_set(
    model, test_dir: Path = None, output_dir: Path = None, mode: str = None
):
    """
    对测试集所有图像进行推理，保存预测 mask。

    Args:
        model: 模型
        test_dir: 测试图像目录
        output_dir: 预测结果输出目录
        mode: 推理模式
    """
    if test_dir is None:
        test_dir = config.TEST_IMAGE_DIR
    if output_dir is None:
        output_dir = config.PREDICTION_DIR
    if mode is None:
        mode = config.INFERENCE_MODE

    test_dir = Path(test_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        [f for f in test_dir.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )

    logger.info(f"找到 {len(image_files)} 张测试图像")
    logger.info(f"推理模式: {mode}, TTA: {config.TTA_ENABLED}")
    if mode == "multiscale":
        logger.info(f"  多尺度因子: {getattr(config, 'MULTI_SCALE_FACTORS', [0.75, 1.0, 1.25])}")

    for img_path in tqdm(image_files, desc="Inference"):
        image = imread(str(img_path))
        if image is None:
            logger.warning(f"无法读取图像: {img_path}，跳过")
            continue

        mask = predict_single(model, image, mode=mode)

        save_path = output_dir / f"{img_path.stem}.npy"
        np.save(save_path, mask)

    logger.info(f"推理完成，结果保存至: {output_dir}")


# ============================================================
# CLI 入口
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MSD 推理")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="模型 checkpoint 路径"
    )
    parser.add_argument(
        "--mode", type=str, default=None,
        choices=["resize", "sliding_window", "full", "multiscale"],
        help="推理模式（默认使用 config.INFERENCE_MODE）",
    )
    parser.add_argument(
        "--no_tta", action="store_true", help="禁用 TTA"
    )
    parser.add_argument(
        "--test_dir", type=str, default=None, help="测试图像目录"
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="预测输出目录"
    )
    args = parser.parse_args()

    # 覆盖 config
    if args.no_tta:
        config.TTA_ENABLED = False
    if args.mode:
        config.INFERENCE_MODE = args.mode

    model = load_trained_model(args.checkpoint)
    predict_test_set(
        model,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        mode=args.mode,
    )

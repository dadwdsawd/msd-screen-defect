"""
本地验证集评测脚本
在验证集上跑完整推理流程（inference + RLE 编解码），与 GT mask 计算 MIoU。
用于诊断训练时的 val MIoU 是否与推理管线的 MIoU 一致。
"""

import argparse
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
import torch
from tqdm import tqdm

import config
from utils import setup_logger, imread, set_seed
from data.mask_converter import rgb_to_mask
from data.split import get_image_mask_paths, stratified_split
from models.model import build_model
from inference import load_trained_model, predict_single
from evaluate import compute_confusion_matrix, compute_iou_per_class

logger = setup_logger("MSD_LocalVal")


def main():
    parser = argparse.ArgumentParser(description="本地验证集 MIoU 评测")
    parser.add_argument("--checkpoint", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--mode", type=str, default="resize",
                        choices=["resize", "sliding_window", "full"],
                        help="推理模式")
    parser.add_argument("--no_tta", action="store_true", help="禁用 TTA")
    parser.add_argument("--val_ratio", type=float, default=None, help="验证集比例")
    parser.add_argument("--seed", type=int, default=None, help="随机种子（用于划分）")
    args = parser.parse_args()

    # 固定种子保证可复现
    seed = args.seed or config.RANDOM_SEED
    set_seed(seed)

    # 加载模型
    model = load_trained_model(args.checkpoint)

    # 获取训练数据并划分
    pairs = get_image_mask_paths()
    logger.info(f"找到 {len(pairs)} 对训练数据")
    train_pairs, val_pairs = stratified_split(pairs, val_ratio=args.val_ratio)
    logger.info(f"训练集: {len(train_pairs)}, 验证集: {len(val_pairs)}")

    # 覆盖 TTA 配置
    if args.no_tta:
        config.TTA_ENABLED = False

    total_cm = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64)
    per_image_miou = []

    for img_path, mask_path in tqdm(val_pairs, desc="Evaluating"):
        # 读取原图
        image = imread(img_path)
        if image is None:
            logger.warning(f"无法读取图像: {img_path}")
            continue

        # 推理预测 mask（原始尺寸 1920×1080）
        pred_mask = predict_single(model, image, mode=args.mode)

        # 读取 GT mask（RGB → label）
        gt_rgb = imread(mask_path)
        gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_BGR2RGB)
        gt_mask = rgb_to_mask(gt_rgb)

        # 确保尺寸一致
        if pred_mask.shape != gt_mask.shape:
            logger.warning(f"尺寸不匹配: pred={pred_mask.shape}, gt={gt_mask.shape} for {Path(img_path).name}")
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)

        # 计算混淆矩阵
        cm = compute_confusion_matrix(pred_mask, gt_mask)
        total_cm += cm

        # 单张 MIoU
        iou_dict, miou = compute_iou_per_class(cm)
        per_image_miou.append(miou)

    # 全局 MIoU
    iou_dict, global_miou = compute_iou_per_class(total_cm)

    print("\n" + "=" * 60)
    print("本地验证集评测报告")
    print("=" * 60)
    print(f"验证集: {len(val_pairs)} 张")
    print(f"推理模式: {args.mode}, TTA: {config.TTA_ENABLED}")
    print(f"Checkpoint: {args.checkpoint}")
    print()

    for cid in sorted(iou_dict.keys()):
        iou_val = iou_dict[cid]
        label = config.CLASSES[cid] if cid < len(config.CLASSES) else str(cid)
        if np.isnan(iou_val):
            print(f"  {label:12s} (ID={cid}):  IoU = N/A (无像素)")
        else:
            print(f"  {label:12s} (ID={cid}):  IoU = {iou_val:.4f}")

    print(f"\n  Global MIoU (classes 1-3): {global_miou:.4f}")

    if per_image_miou:
        per_image_miou = np.array(per_image_miou)
        print(f"  Per-image MIoU mean: {per_image_miou.mean():.4f}")
        print(f"  Per-image MIoU median: {np.median(per_image_miou):.4f}")

    # 与 checkpoint 中记录的 MIoU 对比
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    train_miou = checkpoint.get("best_miou", None)
    if train_miou is not None:
        delta = global_miou - train_miou
        print(f"\n  训练时记录的最佳 MIoU: {train_miou:.4f}")
        print(f"  当前推理管线 MIoU:    {global_miou:.4f}")
        print(f"  差值: {'+' if delta > 0 else ''}{delta:.4f}")
        if abs(delta) > 0.05:
            print(f"  ⚠️  差异较大，推理管线与训练时验证结果不一致！")
        else:
            print(f"  ✓  差异在可接受范围内")

    print("=" * 60)


if __name__ == "__main__":
    main()

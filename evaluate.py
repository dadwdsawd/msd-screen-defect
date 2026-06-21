"""
模块 7: 本地 MIoU 评估
在验证集上计算 Mean IoU，与竞赛评分一致。
"""

import numpy as np
from typing import List, Tuple

import config


def compute_confusion_matrix(
    pred: np.ndarray, target: np.ndarray, num_classes: int = None
) -> np.ndarray:
    """
    计算混淆矩阵。

    Args:
        pred: shape (H, W)，预测的类别 ID
        target: shape (H, W)，真实的类别 ID
        num_classes: 类别数

    Returns:
        cm: shape (num_classes, num_classes)
            cm[i, j] = 真实类别 i 被预测为 j 的像素数
    """
    if num_classes is None:
        num_classes = config.NUM_CLASSES

    # 用 bincount 高效计算
    mask = (target >= 0) & (target < num_classes) & (pred >= 0) & (pred < num_classes)
    linear = target[mask] * num_classes + pred[mask]
    cm = np.bincount(linear, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    return cm


def compute_iou_per_class(
    cm: np.ndarray, class_ids: List[int] = None
) -> Tuple[dict, float]:
    """
    根据混淆矩阵计算各类别 IoU 和 MIoU。

    Args:
        cm: (num_classes, num_classes) 混淆矩阵
        class_ids: 参与 MIoU 计算的类别 ID 列表（不含 background）

    Returns:
        iou_dict: {class_id: iou_value}
        miou: Mean IoU（仅对 class_ids 取平均）
    """
    if class_ids is None:
        class_ids = config.EVAL_CLASS_IDS

    iou_dict = {}
    for cid in range(cm.shape[0]):
        # TP = cm[cid, cid]
        # FP = sum(cm[:, cid]) - TP
        # FN = sum(cm[cid, :]) - TP
        tp = cm[cid, cid]
        fp = cm[:, cid].sum() - tp
        fn = cm[cid, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            iou_dict[cid] = tp / denom
        else:
            iou_dict[cid] = float("nan")

    # MIoU 仅对 eval_class_ids 计算
    eval_ious = [iou_dict[cid] for cid in class_ids if not np.isnan(iou_dict[cid])]
    if len(eval_ious) == 0:
        miou = 0.0
    else:
        miou = float(np.mean(eval_ious))

    return iou_dict, miou


def evaluate_single(pred_mask: np.ndarray, target_mask: np.ndarray) -> dict:
    """
    单张图像评估：计算混淆矩阵 → IoU → MIoU。

    Args:
        pred_mask: (H, W) 预测标签
        target_mask: (H, W) 真实标签

    Returns:
        {
            "miou": float,
            "iou_per_class": {cid: float, ...},
            "confusion_matrix": np.ndarray
        }
    """
    cm = compute_confusion_matrix(pred_mask, target_mask)
    iou_dict, miou = compute_iou_per_class(cm)
    return {
        "miou": miou,
        "iou_per_class": iou_dict,
        "confusion_matrix": cm,
    }


def evaluate_dataset(
    pred_masks: List[np.ndarray], target_masks: List[np.ndarray]
) -> dict:
    """
    在整个数据集上评估。

    Args:
        pred_masks: 预测 mask 列表
        target_masks: 真实 mask 列表

    Returns:
        {
            "miou": float,
            "iou_per_class": {cid: float, ...},
            "total_confusion_matrix": np.ndarray
        }
    """
    assert len(pred_masks) == len(target_masks), "预测和真实 mask 数量不一致"

    total_cm = np.zeros(
        (config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64
    )
    for pred, target in zip(pred_masks, target_masks):
        cm = compute_confusion_matrix(pred, target)
        total_cm += cm

    iou_dict, miou = compute_iou_per_class(total_cm)
    return {
        "miou": miou,
        "iou_per_class": iou_dict,
        "total_confusion_matrix": total_cm,
    }


def print_evaluation_report(result: dict):
    """打印详细的评估报告。"""
    print("\n" + "=" * 50)
    print("评估报告 (Evaluation Report)")
    print("=" * 50)

    for cid in sorted(result["iou_per_class"].keys()):
        iou = result["iou_per_class"][cid]
        label = config.CLASSES[cid] if cid < len(config.CLASSES) else str(cid)
        if np.isnan(iou):
            print(f"  {label:12s} (ID={cid}):  IoU = N/A (no pixels)")
        else:
            print(f"  {label:12s} (ID={cid}):  IoU = {iou:.4f}")

    print(f"\n  MIoU (不含 Background) = {result['miou']:.4f}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    # 单元测试：构造已知的极端 case 检查计算正确性
    print("=== MIoU 评估 单元测试 ===\n")

    # Test 1: 完全一致的 mask
    target = np.array([[0, 1, 2], [0, 1, 2], [3, 3, 3]], dtype=np.int64)
    pred = target.copy()
    result = evaluate_single(pred, target)
    assert result["miou"] == 1.0, f"完全一致时 MIoU 应为 1.0，实际: {result['miou']}"
    print("✓ 完全一致 mask → MIoU=1.0")

    # Test 2: 完全不重叠的 mask（预测全为 Background，eval 类别无任何 TP）
    pred = np.zeros_like(target)
    result = evaluate_single(pred, target)
    assert result["miou"] == 0.0, f"完全不重叠时 MIoU 应为 0.0，实际: {result['miou']}"
    print("✓ 完全不重叠 → MIoU=0.0")

    # Test 3: 一半重叠的 mask
    pred = np.zeros_like(target)
    pred[:, :] = 1  # 全部预测为 1
    result = evaluate_single(pred, target)
    print(f"✓ 全部预测为类别 1 的 MIoU = {result['miou']:.4f}")
    print("  各类 IoU:", {k: f"{v:.4f}" for k, v in result['iou_per_class'].items()})

    # Test 4: 数据集级别评估
    preds = [target, pred]
    tgts = [target, target]
    result = evaluate_dataset(preds, tgts)
    print(f"\n✓ 数据集级别 MIoU = {result['miou']:.4f}")

    print("\n所有 MIoU 评估测试通过！")
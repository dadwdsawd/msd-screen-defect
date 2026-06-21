"""
辅助模块: 损失函数
支持 CrossEntropyLoss、DiceLoss、FocalLoss 及其组合。

v3 修复: ignore_index=0 → ignore_index=-1
  背景(class 0) 是合法前景类，必须参与 CE 和 Focal 的梯度计算。
  Dice 仍忽略 class 0，专注缺陷区域的重叠度。
"""

import sys
from pathlib import Path

# 将项目根目录添加到 sys.path，以支持直接运行此文件
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class segmentation.
    
    对每个类别独立计算 Dice，然后取均值（不含 background 可选）。
    """

    def __init__(self, smooth: float = 1e-6, ignore_index: int = 0):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) long labels

        Returns:
            dice_loss: scalar
        """
        pred = F.softmax(pred, dim=1)
        B, C, H, W = pred.shape

        # One-hot encode target
        target_one_hot = F.one_hot(target, num_classes=C).permute(0, 3, 1, 2).float()

        dice_scores = []
        for c in range(C):
            if c == self.ignore_index:
                continue
            pred_c = pred[:, c, ...].contiguous().view(B, -1)
            target_c = target_one_hot[:, c, ...].contiguous().view(B, -1)

            intersection = (pred_c * target_c).sum(dim=1)
            union = pred_c.sum(dim=1) + target_c.sum(dim=1)

            dice_c = (2.0 * intersection + self.smooth) / (union + self.smooth)
            dice_scores.append(dice_c)

        dice = torch.stack(dice_scores, dim=1).mean()
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with class-specific alpha support.
    CE(p) = -alpha * (1 - p)^gamma * log(p)

    Args:
        alpha: scalar or list of length num_classes (class-specific weights)
        gamma: focusing parameter (default from config.FOCAL_GAMMA)
        ignore_index: label to ignore in loss computation
    """

    def __init__(self, alpha=0.25, gamma=None, ignore_index: int = -1):
        super().__init__()
        if gamma is None:
            gamma = getattr(config, 'FOCAL_GAMMA', 1.0)
        self.gamma = gamma
        self.ignore_index = ignore_index

        # 支持类别特定 alpha: [bg_weight, oil_weight, stain_weight, scratch_weight]
        if isinstance(alpha, (list, tuple)):
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))
        else:
            self.register_buffer('alpha', torch.tensor([alpha], dtype=torch.float32))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) long labels

        Returns:
            focal_loss: scalar
        """
        log_probs = F.log_softmax(pred, dim=1)
        probs = torch.exp(log_probs)

        # Gather log_probs for target class
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2)
        log_probs_target = (log_probs * target_one_hot).sum(dim=1)
        probs_target = (probs * target_one_hot).sum(dim=1)

        # 类别特定 alpha: 根据 target 类别选择对应的 alpha 值
        if len(self.alpha) > 1:
            # alpha shape: (C,) → 根据 target 索引 → (B, H, W)
            alpha_gathered = self.alpha[target.clamp(0, len(self.alpha) - 1)]
        else:
            alpha_gathered = self.alpha[0]

        focal_weight = alpha_gathered * (1.0 - probs_target) ** self.gamma
        loss = -focal_weight * log_probs_target

        # Mask out ignore_index
        if self.ignore_index is not None:
            mask = (target != self.ignore_index).float()
            loss = loss * mask
            loss = loss.sum() / (mask.sum() + 1e-8)
        else:
            loss = loss.mean()

        return loss


class CombinedLoss(nn.Module):
    """
    组合损失函数：weight_ce * CE + weight_dice * Dice + weight_focal * Focal

    CE 和 Focal 不忽略背景 (ignore_index=-1)，让模型学会"正常屏幕"长什么样。
    Dice 忽略背景 (dice_ignore_index=0)，专注缺陷区域的重叠度。
    """

    def __init__(
        self,
        ce_weight: float = None,
        dice_weight: float = None,
        focal_weight: float = 0.0,
        num_classes: int = None,
        ignore_index: int = -1,          # CE / Focal: -1 = 不忽略任何类
        dice_ignore_index: int = 0,      # Dice: 0 = 忽略背景，专注缺陷
        label_smoothing: float = None,
        focal_alpha=0.25,                # Focal Loss alpha (scalar or list)
        focal_gamma=None,                # Focal Loss gamma (None = use config default)
    ):
        super().__init__()
        if ce_weight is None:
            ce_weight = config.CE_WEIGHT
        if dice_weight is None:
            dice_weight = config.DICE_WEIGHT
        if num_classes is None:
            num_classes = config.NUM_CLASSES
        if label_smoothing is None:
            label_smoothing = config.LABEL_SMOOTHING

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

        self.ce_loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        self.dice_loss = DiceLoss(ignore_index=dice_ignore_index) if dice_weight > 0 else None
        self.focal_loss = (
            FocalLoss(alpha=focal_alpha, gamma=focal_gamma, ignore_index=ignore_index)
            if focal_weight > 0 else None
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits (未经过 softmax)
            target: (B, H, W) long labels

        Returns:
            total_loss: scalar
        """
        loss = 0.0

        if self.ce_weight > 0:
            loss += self.ce_weight * self.ce_loss(pred, target)

        if self.dice_loss is not None and self.dice_weight > 0:
            loss += self.dice_weight * self.dice_loss(pred, target)

        if self.focal_loss is not None and self.focal_weight > 0:
            loss += self.focal_weight * self.focal_loss(pred, target)

        return loss


def build_loss() -> nn.Module:
    """
    根据 config.LOSS_TYPE 构建损失函数。

    支持:
        - "ce": 纯 CrossEntropyLoss
        - "dice": 纯 DiceLoss（忽略背景）
        - "focal": 纯 FocalLoss
        - "ce_dice": CE + Dice
        - "ce_dice_focal": CE + Dice + Focal（推荐）
    """
    loss_type = config.LOSS_TYPE.lower()

    if loss_type == "ce":
        return nn.CrossEntropyLoss(
            ignore_index=-1,                 # 不忽略背景
            label_smoothing=config.LABEL_SMOOTHING,
        )
    elif loss_type == "dice":
        return DiceLoss(ignore_index=0)      # Dice 忽略背景
    elif loss_type == "focal":
        return FocalLoss(ignore_index=-1)    # 不忽略背景
    elif loss_type == "ce_dice":
        return CombinedLoss(
            ce_weight=config.CE_WEIGHT,
            dice_weight=config.DICE_WEIGHT,
            focal_weight=0.0,
        )
    elif loss_type == "ce_dice_focal":
        focal_alpha = getattr(config, 'FOCAL_ALPHA', 0.25)
        focal_gamma = getattr(config, 'FOCAL_GAMMA', None)
        return CombinedLoss(
            ce_weight=config.CE_WEIGHT,
            dice_weight=config.DICE_WEIGHT,
            focal_weight=config.FOCAL_WEIGHT,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )
    else:
        raise ValueError(f"不支持的损失类型: {loss_type}")

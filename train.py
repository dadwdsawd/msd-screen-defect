"""
模块 5: 训练循环 + 验证
完整的训练流程，包含 warmup、早停、checkpoint 保存。
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from utils import set_seed, setup_logger, AverageMeter, save_checkpoint
from data.split import get_image_mask_paths, stratified_split
from data.dataset import build_dataloaders
from models.model import build_model, print_model_info
from models.loss import build_loss
from evaluate import compute_confusion_matrix, compute_iou_per_class
from inference import predict_single
from data.mask_converter import rgb_to_mask


logger = setup_logger("MSD_Train")


# ============================================================
# 辅助函数：学习率 warmup
# ============================================================
class WarmupScheduler:
    """线性 warmup scheduler，包装在基础 scheduler 外层。"""

    def __init__(self, optimizer, warmup_epochs: int, base_scheduler=None):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.current_epoch = 0
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self):
        self.current_epoch += 1
        if self.current_epoch <= self.warmup_epochs:
            scale = self.current_epoch / max(1, self.warmup_epochs)
            for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                pg["lr"] = base_lr * scale
        elif self.base_scheduler:
            self.base_scheduler.step()

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]


# ============================================================
# 训练一个 epoch
# ============================================================
def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    scaler: GradScaler = None,
    use_amp: bool = False,
) -> Dict[str, float]:
    """训练一个 epoch，返回平均 loss。"""
    model.train()
    loss_meter = AverageMeter()

    pbar = tqdm(loader, desc="Train", leave=False)
    for batch in pbar:
        images = batch["image"].to(config.DEVICE, non_blocking=True)
        masks = batch["mask"].to(config.DEVICE, non_blocking=True)

        optimizer.zero_grad()

        if use_amp and scaler:
            with autocast():
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            optimizer.step()

        loss_meter.update(loss.item(), n=images.size(0))
        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})

    return {"train_loss": loss_meter.avg}


# ============================================================
# 验证
# ============================================================
@torch.no_grad()
def validate(model: nn.Module, loader, criterion: nn.Module) -> Dict[str, float]:
    """验证一个 epoch，返回 val_loss 和 MIoU。"""
    model.eval()
    loss_meter = AverageMeter()
    total_cm = np.zeros(
        (config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64
    )

    pbar = tqdm(loader, desc="Val", leave=False)
    for batch in pbar:
        images = batch["image"].to(config.DEVICE, non_blocking=True)
        masks = batch["mask"].to(config.DEVICE, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        loss_meter.update(loss.item(), n=images.size(0))

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        targets = masks.cpu().numpy()

        for pred, target in zip(preds, targets):
            cm = compute_confusion_matrix(pred, target, num_classes=config.NUM_CLASSES)
            total_cm += cm

        pbar.set_postfix({"loss": f"{loss_meter.avg:.4f}"})

    iou_dict, miou = compute_iou_per_class(total_cm, class_ids=config.EVAL_CLASS_IDS)

    return {
        "val_loss": loss_meter.avg,
        "val_miou": miou,
        "iou_per_class": iou_dict,
    }


# ============================================================
# 全分辨率对齐验证（使用推理管线，val MIoU 直接反映实际得分）
# ============================================================
@torch.no_grad()
def validate_align(
    model: nn.Module,
    val_pairs: list,
    inference_mode: str = "sliding_window",
    use_tta: bool = True,
) -> Dict[str, float]:
    """
    全分辨率验证——使用与提交完全一致的推理管线。

    直接读取原始分辨率(1920×1080)图像，用 predict_single 推理，
    与 GT mask 计算全分辨率 MIoU。此 MIoU 与提交得分高度相关。

    Args:
        model: 模型
        val_pairs: [(img_path, mask_path), ...]
        inference_mode: 推理模式（resize / sliding_window / multiscale）
        use_tta: 是否使用 TTA

    Returns:
        metrics dict 包含 val_miou, iou_per_class, per_image_median
    """
    from utils import imread

    model.eval()
    total_cm = np.zeros(
        (config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.int64
    )
    per_image_mious = []

    pbar = tqdm(val_pairs, desc="Val(align)", leave=False)
    for img_path, mask_path in pbar:
        # 读取全分辨率原图
        image = imread(img_path)
        if image is None:
            logger.warning(f"无法读取图像: {img_path}")
            continue

        # 读取全分辨率 GT mask（RGB → label）
        gt_rgb = imread(mask_path)
        gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_BGR2RGB)
        gt_mask = rgb_to_mask(gt_rgb)

        # 推理（全分辨率）
        pred_mask = predict_single(model, image, mode=inference_mode, use_tta=use_tta)

        # 确保尺寸一致
        if pred_mask.shape != gt_mask.shape:
            logger.warning(f"尺寸不匹配: pred={pred_mask.shape}, gt={gt_mask.shape}")
            pred_mask = cv2.resize(pred_mask, (gt_mask.shape[1], gt_mask.shape[0]),
                                   interpolation=cv2.INTER_NEAREST)

        # 计算混淆矩阵
        cm = compute_confusion_matrix(pred_mask, gt_mask, num_classes=config.NUM_CLASSES)
        total_cm += cm

        # 单张 MIoU
        iou_dict_single, miou_single = compute_iou_per_class(cm, class_ids=config.EVAL_CLASS_IDS)
        per_image_mious.append(miou_single)

        pbar.set_postfix({"miou": f"{miou_single:.4f}"})

    # 全局 MIoU
    iou_dict, global_miou = compute_iou_per_class(total_cm, class_ids=config.EVAL_CLASS_IDS)

    result = {
        "val_miou": global_miou,
        "iou_per_class": iou_dict,
    }

    if per_image_mious:
        per_image_mious = np.array(per_image_mious)
        result["per_image_miou_mean"] = float(per_image_mious.mean())
        result["per_image_miou_median"] = float(np.median(per_image_mious))

    return result


# ============================================================
# 主训练函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="MSD 手机屏幕缺陷分割 训练")
    parser.add_argument("--resume", type=str, default=None, help="resume from checkpoint")
    parser.add_argument("--finetune", type=str, default=None,
                        help="从 checkpoint 加载权重但重置 optimizer/scheduler（用于更改超参后继续训练）")
    parser.add_argument("--epochs", type=int, default=None, help="override config epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="override config batch_size")
    args = parser.parse_args()

    # 固定随机种子
    set_seed(config.RANDOM_SEED)

    # TensorBoard
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = config.LOG_DIR / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    logger.info(f"TensorBoard 日志目录: {log_dir}")

    # 1. 数据准备
    logger.info("准备数据集...")
    pairs = get_image_mask_paths()
    logger.info(f"找到 {len(pairs)} 对图像-掩码")

    train_pairs, val_pairs = stratified_split(pairs)
    logger.info(f"训练集: {len(train_pairs)} 张, 验证集: {len(val_pairs)} 张")

    batch_size = args.batch_size or config.BATCH_SIZE
    train_loader, val_loader = build_dataloaders(
        train_pairs, val_pairs, batch_size=batch_size
    )
    logger.info(
        f"DataLoader: train={len(train_loader)} batches, val={len(val_loader)} batches"
    )

    # 2. 模型构建
    logger.info("构建模型...")
    model = build_model()
    model = model.to(config.DEVICE)
    print_model_info(model)

    # 3. 损失函数、优化器、调度器
    criterion = build_loss()
    criterion = criterion.to(config.DEVICE)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.LR_T_MAX, eta_min=config.LR_MIN
    )

    scheduler = WarmupScheduler(
        optimizer,
        warmup_epochs=config.WARMUP_EPOCHS,
        base_scheduler=base_scheduler,
    )

    # AMP
    use_amp = config.AMP_ENABLED and config.DEVICE.type == "cuda"
    scaler = GradScaler(enabled=use_amp)

    # 恢复 / finetune
    start_epoch = 0
    best_miou = 0.0
    if args.finetune:
        logger.info(f"Finetune 模式: 从 {args.finetune} 加载权重，重置 optimizer/scheduler")
        checkpoint = torch.load(args.finetune, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        # 不加载 optimizer / scheduler——用新的超参重新初始化
        finetune_lr = getattr(config, 'FINETUNE_LR', 1e-4)
        finetune_epochs = getattr(config, 'FINETUNE_EPOCHS', 80)
        for pg in optimizer.param_groups:
            pg["lr"] = finetune_lr
            pg["initial_lr"] = finetune_lr
        # 重新创建 scheduler（T_max 适应 finetune epochs）
        base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=finetune_epochs, eta_min=config.LR_MIN
        )
        scheduler = WarmupScheduler(
            optimizer, warmup_epochs=config.WARMUP_EPOCHS, base_scheduler=base_scheduler
        )
        epochs = finetune_epochs
        logger.info(f"  Finetune lr={finetune_lr}, epochs={finetune_epochs}")
        logger.info(f"  原 checkpoint best MIoU={checkpoint.get('best_miou', 0.0):.4f}（未继承）")
    elif args.resume:
        logger.info(f"从 checkpoint 恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config.DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if checkpoint.get("scheduler_state_dict") and base_scheduler:
            base_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint.get("epoch", 0)
        best_miou = checkpoint.get("best_miou", 0.0)
        epochs = args.epochs or config.EPOCHS
    else:
        epochs = args.epochs or config.EPOCHS

    patience_counter = 0

    logger.info(f"开始训练: {epochs} epochs (from epoch {start_epoch + 1})")
    logger.info(f"设备: {config.DEVICE}, AMP: {use_amp}")

    for epoch in range(start_epoch, epochs):
        logger.info(f"\n{'='*40}\nEpoch {epoch + 1}/{epochs}\n{'='*40}")

        # 训练
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, use_amp
        )
        logger.info(f"Train Loss: {train_metrics['train_loss']:.4f}")

        # 验证
        val_metrics = validate(model, val_loader, criterion)
        logger.info(f"Val Loss: {val_metrics['val_loss']:.4f}")
        logger.info(f"Val MIoU: {val_metrics['val_miou']:.4f}")

        # 全分辨率对齐验证（仅在配置启用时运行）
        val_align_mode = getattr(config, 'VAL_INFERENCE_MODE', None)
        if val_align_mode:
            val_align = validate_align(
                model, val_pairs,
                inference_mode=val_align_mode,
                use_tta=config.TTA_ENABLED,
            )
            logger.info(f"Val MIoU (align/{val_align_mode}): {val_align['val_miou']:.4f}")
            if "per_image_miou_median" in val_align:
                logger.info(f"  Per-image MIoU median: {val_align['per_image_miou_median']:.4f}")
            # 用对齐的 MIoU 覆盖 val_metrics，用于早停和 checkpoint 保存
            val_metrics["val_miou_align"] = val_align["val_miou"]

        for cid, iou_val in val_metrics["iou_per_class"].items():
            if not np.isnan(iou_val):
                logger.info(f"  IoU class {cid} ({config.CLASSES[cid]}): {iou_val:.4f}")

        # 学习率更新
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # TensorBoard 记录
        writer.add_scalar("Loss/train", train_metrics["train_loss"], epoch)
        writer.add_scalar("Loss/val", val_metrics["val_loss"], epoch)
        writer.add_scalar("Metrics/MIoU", val_metrics["val_miou"], epoch)
        if "val_miou_align" in val_metrics:
            writer.add_scalar("Metrics/MIoU_align", val_metrics["val_miou_align"], epoch)
        writer.add_scalar("LR", current_lr, epoch)
        for cid, iou_val in val_metrics["iou_per_class"].items():
            if not np.isnan(iou_val):
                writer.add_scalar(f"IoU/class_{cid}", iou_val, epoch)

        # 保存最佳模型 + 早停
        # 优先使用对齐验证的 MIoU（与提交得分更相关），否则用 resize 验证的 MIoU
        eval_miou = val_metrics.get("val_miou_align", val_metrics["val_miou"])
        is_best = eval_miou > best_miou
        if is_best:
            best_miou = eval_miou
            patience_counter = 0
            logger.info(f"  ✅ 新的最佳 MIoU: {best_miou:.4f}")

            checkpoint_path = config.CHECKPOINT_DIR / f"epoch_{epoch + 1}_miou_{best_miou:.4f}.pth"
            save_checkpoint(
                model, optimizer, base_scheduler,
                epoch + 1, best_miou,
                str(checkpoint_path), is_best=True,
            )
        else:
            patience_counter += 1
            logger.info(f"  MIoU 未提升 ({eval_miou:.4f} < {best_miou:.4f})，patience: {patience_counter}/{config.EARLY_STOPPING_PATIENCE}")

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            logger.info(f"\n早停触发 (patience={config.EARLY_STOPPING_PATIENCE})，结束训练。")
            break

    writer.close()
    logger.info(f"\n训练结束。最佳 MIoU: {best_miou:.4f}")
    logger.info(f"最佳模型保存于: {config.CHECKPOINT_DIR / 'best_model.pth'}")


if __name__ == "__main__":
    main()
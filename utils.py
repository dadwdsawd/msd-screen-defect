"""
通用工具函数 —— MSD 手机屏幕缺陷分割
"""

import os
import random
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# 尝试导入 cv2，若不可用则报错提示
try:
    import cv2
except ImportError:
    raise ImportError("请安装 opencv-python: pip install opencv-python")


# ============================================================
# 图像读取（解决 Windows 下 cv2.imread 不支持中文路径的问题）
# ============================================================
def imread(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    """
    使用 np.fromfile + cv2.imdecode 读取图像，支持中文/Unicode 路径。

    Args:
        path: 图像文件路径
        flags: OpenCV 读取标志，默认 IMREAD_COLOR

    Returns:
        解码后的图像数组（BGR 顺序），读取失败返回 None
    """
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


# ============================================================
# 随机种子固定（保证可复现性）
# ============================================================
def set_seed(seed: int = 42):
    """固定 Python、NumPy、PyTorch 的随机种子。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 日志配置
# ============================================================
def setup_logger(name: str = "MSD", log_file: str = None, level=logging.INFO):
    """创建统一的 logger。"""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件输出（可选）
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# ============================================================
# 进度平均计算
# ============================================================
class AverageMeter:
    """方便计算和记录平均值（如 loss、IoU）。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum_val = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum_val += val * n
        self.count += n
        self.avg = self.sum_val / self.count


# ============================================================
# 模型保存 / 加载
# ============================================================
def save_checkpoint(
    model, optimizer, scheduler, epoch, best_miou, save_path: str, is_best: bool = False
):
    """保存模型 checkpoint（原子写入：先写临时文件再重命名，防止写入中断导致损坏）。"""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "best_miou": best_miou,
    }
    # 原子写入：先写临时文件，成功后再重命名
    save_path = Path(save_path)
    tmp_path = save_path.with_suffix(".tmp")
    torch.save(checkpoint, str(tmp_path))
    tmp_path.replace(save_path)

    if is_best:
        best_path = save_path.parent / "best_model.pth"
        best_tmp = best_path.with_suffix(".tmp")
        torch.save(checkpoint, str(best_tmp))
        best_tmp.replace(best_path)
        # 同时保留 epoch 命名的副本，作为多重保险
        torch.save(checkpoint, str(save_path))


def load_checkpoint(model, checkpoint_path: str, device: torch.device):
    """加载模型 checkpoint，返回 epoch 和 best_miou。"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("best_miou", 0.0)


# ============================================================
# 计时器
# ============================================================
class Timer:
    """简单的计时器上下文管理器。"""

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.elapsed = self.end - self.start

    @property
    def elapsed_str(self):
        return f"{self.elapsed:.2f}s"
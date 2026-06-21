"""
辅助模块: 生成提交 CSV
遍历测试集预测结果，生成标准 CSV 提交文件。
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from rle import mask_to_rle
from utils import setup_logger

logger = setup_logger("MSD_Submit")


def load_predictions(pred_dir: Path) -> dict:
    """
    从预测目录加载所有 npy 文件。

    Args:
        pred_dir: 存放 .npy 预测文件的目录

    Returns:
        {image_stem: np.ndarray mask (H, W)}
    """
    pred_dir = Path(pred_dir)
    predictions = {}

    npy_files = sorted(pred_dir.glob("*.npy"))
    logger.info(f"从 {pred_dir} 加载了 {len(npy_files)} 个预测文件")

    for npy_file in tqdm(npy_files, desc="Loading predictions"):
        stem = npy_file.stem
        mask = np.load(npy_file)
        predictions[stem] = mask

    return predictions


def generate_submission(
    predictions: dict,
    output_path: str = None,
    image_ids: List[str] = None,
) -> str:
    """
    生成符合竞赛格式的 CSV 提交文件。

     CSV 格式:
         id, rle
         test_0001_1, 起始位置 连续长度 ...
         test_0001_2, 0 0
        ...

    Args:
        predictions: {image_stem: np.ndarray mask (H, W)}
        output_path: CSV 保存路径
        image_ids: 测试图像 ID 列表（默认使用 predictions 的 key）

    Returns:
        output_path: 生成的 CSV 文件路径
    """
    if output_path is None:
        output_path = config.SUBMISSION_DIR / "submission.csv"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if image_ids is None:
        image_ids = sorted(predictions.keys())

    rows = []

    for img_id in tqdm(image_ids, desc="Generating RLE"):
        if img_id not in predictions:
            # 如果某张图没有预测（空 mask），全部填 0 0
            logger.warning(f"未找到 {img_id} 的预测结果，将填入空 mask")
            for class_id in [1, 2, 3]:
                label = f"{img_id}_{class_id}"
                rows.append((label, "0 0"))
            continue

        mask = predictions[img_id]

        for class_id in [1, 2, 3]:
            label = f"{img_id}_{class_id}"
            binary_mask = (mask == class_id).astype(np.uint8)
            rle_str = mask_to_rle(binary_mask)
            rows.append((label, rle_str))

    df = pd.DataFrame(rows, columns=["id", "rle"])
    df.to_csv(output_path, index=False)

    logger.info(f"提交文件已生成: {output_path}")
    logger.info(f"  总行数: {len(df)}")
    logger.info(f"  图像数: {len(image_ids)}")

    return str(output_path)


def validate_submission(csv_path: str):
    """
    验证生成的 CSV 文件格式是否正确。

    检查项:
        1. 列名正确
        2. 行数 = 测试图像数 × 3
        3. 无空值 / NaN
        4. RLE 格式检查（至少不是空字符串）
    """
    df = pd.read_csv(csv_path)

    # 1. 列名
    assert list(df.columns) == ["id", "rle"], f"列名不正确: {df.columns.tolist()}"

    # 2. 无 NaN
    assert not df.isnull().any().any(), "CSV 中包含 NaN 值"

    # 3. RLE 非空
    assert (df["rle"].astype(str).str.strip() != "").all(), "存在空的 RLE 字符串"

    # 4. 行数 = 3 的倍数
    assert len(df) % 3 == 0, f"行数 ({len(df)}) 不是 3 的倍数"

    # 5. 检查 ID 格式: xxx_1, xxx_2, xxx_3
    suffixes = df["id"].apply(lambda x: x.split("_")[-1])
    valid_suffixes = {"1", "2", "3"}
    assert suffixes.isin(valid_suffixes).all(), f"存在无效的后缀: {set(suffixes) - valid_suffixes}"

    logger.info(f"✅ 提交文件验证通过")
    logger.info(f"  行数: {len(df)}")
    logger.info(f"  图像数: {len(df) // 3}")
    logger.info(f"  空 mask 数量: {(df['rle'] == '0 0').sum()} ({df['rle'].eq('0 0').mean() * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="MSD 生成提交 CSV")
    parser.add_argument(
        "--pred_dir", type=str, default=None,
        help="预测 npy 文件目录（默认 config.PREDICTION_DIR）",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="CSV 输出路径（默认 config.SUBMISSION_DIR / submission.csv）",
    )
    parser.add_argument(
        "--test_dir", type=str, default=None,
        help="测试图像目录（用于获取图像 ID）",
    )
    parser.add_argument(
        "--validate", action="store_true", help="生成后验证 CSV 格式"
    )
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir) if args.pred_dir else config.PREDICTION_DIR

    # 获取测试图像 ID
    if args.test_dir:
        test_dir = Path(args.test_dir)
    else:
        test_dir = config.TEST_IMAGE_DIR

    if test_dir.exists():
        image_ids = sorted(
            [f.stem for f in test_dir.iterdir()
             if f.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        logger.info(f"测试集图像数: {len(image_ids)}")
    else:
        image_ids = sorted(predictions.keys()) if "predictions" in dir() else None
        logger.warning(f"测试目录不存在: {test_dir}，将使用预测文件中的 ID")

    # 加载预测
    predictions = load_predictions(pred_dir)

    # 生成提交
    output_path = generate_submission(
        predictions,
        output_path=args.output,
        image_ids=image_ids,
    )

    # 验证
    if args.validate:
        validate_submission(output_path)


if __name__ == "__main__":
    main()
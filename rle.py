"""
模块 6: Mask → RLE 编码
将预测 mask 转为 RLE 字符串，用于竞赛提交。
"""

import numpy as np


def mask_to_rle(mask: np.ndarray) -> str:
    """
    将二值 mask 转为 RLE 字符串。

    RLE 格式: 起始位置 连续长度 起始位置 连续长度 ...
    像素编号从 1 开始，按行扫描（row-major / C order）。

    空 mask 返回 "0 0"。

    Args:
        mask: shape (H, W)，0/1 二值 numpy 数组（uint8 或 bool）

    Returns:
        rle_str: RLE 编码字符串
    """
    pixels = mask.flatten(order="C")  # row-major
    # 前后补 0 便于差分计算
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1  # 变化点位置（1-indexed）
    runs[1::2] -= runs[::2]  # 计算连续长度

    if len(runs) == 0:
        return "0 0"

    return " ".join(map(str, runs.tolist()))


def rle_to_mask(rle_str: str, shape=(1080, 1920)) -> np.ndarray:
    """
    将 RLE 字符串解码为二值 mask（用于验证 encode→decode 一致性）。

    Args:
        rle_str: RLE 编码字符串
        shape: (H, W) 原始图像尺寸

    Returns:
        mask: shape (H, W)，dtype=uint8 二值数组
    """
    if rle_str.strip() == "0 0":
        return np.zeros(shape, dtype=np.uint8)

    s = list(map(int, rle_str.strip().split()))
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)

    for i in range(0, len(s), 2):
        start = s[i] - 1  # 转 0-indexed
        length = s[i + 1]
        mask[start : start + length] = 1

    return mask.reshape(shape, order="C")


def rle_encode_decode_test(mask: np.ndarray) -> bool:
    """
    验证 RLE 编解码的往返一致性。

    Args:
        mask: shape (H, W)，0/1 二值数组

    Returns:
        True 如果 encode → decode 后与原始 mask 完全一致
    """
    rle = mask_to_rle(mask)
    decoded = rle_to_mask(rle, shape=mask.shape)
    return np.array_equal(mask, decoded)


def masks_to_rle_batch(pred_masks: np.ndarray) -> list:
    """
    将一批多类别预测 mask 转为 RLE 列表。

    Args:
        pred_masks: shape (N, H, W)，值为类别 ID（0-3）的 uint8

    Returns:
        rle_list: [{"class_id": 1, "rle": "..."}, ...]
    """
    results = []
    for class_id in [1, 2, 3]:
        binary = (pred_masks == class_id).astype(np.uint8)
        rle = mask_to_rle(binary)
        results.append({"class_id": class_id, "rle": rle})
    return results


if __name__ == "__main__":
    # 单元测试：RLE 编解码往返一致性
    print("=== RLE 编解码 单元测试 ===\n")

    # Test 1: 空 mask
    empty_mask = np.zeros((1080, 1920), dtype=np.uint8)
    assert rle_encode_decode_test(empty_mask), "空 mask 测试失败"
    print("✓ 空 mask 测试通过")

    # Test 2: 全 1 mask
    full_mask = np.ones((1080, 1920), dtype=np.uint8)
    assert rle_encode_decode_test(full_mask), "全 1 mask 测试失败"
    print("✓ 全 1 mask 测试通过")

    # Test 3: 随机 mask
    rng = np.random.RandomState(42)
    random_mask = (rng.rand(1080, 1920) > 0.5).astype(np.uint8)
    assert rle_encode_decode_test(random_mask), "随机 mask 测试失败"
    print("✓ 随机 mask 测试通过")

    # Test 4: 仅一列有值的 mask
    col_mask = np.zeros((10, 10), dtype=np.uint8)
    col_mask[:, 3] = 1
    assert rle_encode_decode_test(col_mask), "单列 mask 测试失败"
    print("✓ 单列 mask 测试通过")

    # Test 5: 多类别转换
    multi_class = np.zeros((10, 10), dtype=np.uint8)
    multi_class[1:3, 1:3] = 1
    multi_class[5:7, 5:7] = 2
    multi_class[8:, 8:] = 3
    rle_results = masks_to_rle_batch(multi_class)
    print(f"✓ 多类别 RLE 转换: {len(rle_results)} 个类别")
    for r in rle_results:
        print(f"   类别 {r['class_id']}: {r['rle'][:50]}...")

    print("\n所有 RLE 编解码测试通过！")
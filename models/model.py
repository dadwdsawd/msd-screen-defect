"""
模块 4: 分割模型定义
使用 segmentation_models_pytorch 快速搭建语义分割模型。
"""

import sys
from pathlib import Path

# 将项目根目录添加到 sys.path，以支持直接运行此文件
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise ImportError(
        "请安装 segmentation-models-pytorch: pip install segmentation-models-pytorch"
    )

import config


def build_model(
    model_name: str = None,
    encoder_name: str = None,
    encoder_weights: str = None,
    in_channels: int = None,
    classes: int = None,
    activation: str = None,
) -> nn.Module:
    """
    根据配置构建分割模型。

    Args:
        model_name: 模型架构名称（"Unet", "DeepLabV3Plus", "FPN" 等）
        encoder_name: backbone 名称（"resnet50", "efficientnet-b3" 等）
        encoder_weights: 预训练权重（"imagenet", None 等）
        in_channels: 输入通道数
        classes: 输出类别数
        activation: 输出激活函数（None 表示不激活，由 loss 处理）

    Returns:
        model: nn.Module
    """
    if model_name is None:
        model_name = config.MODEL_NAME
    if encoder_name is None:
        encoder_name = config.ENCODER_NAME
    if encoder_weights is None:
        encoder_weights = config.ENCODER_WEIGHTS
    if in_channels is None:
        in_channels = config.IN_CHANNELS
    if classes is None:
        classes = config.NUM_CLASSES
    if activation is None:
        activation = config.ACTIVATION

    # 映射模型名称到 smp 的类
    model_map = {
        "Unet": smp.Unet,
        "DeepLabV3Plus": smp.DeepLabV3Plus,
        "DeepLabV3": smp.DeepLabV3,
        "FPN": smp.FPN,
        "Linknet": smp.Linknet,
        "PSPNet": smp.PSPNet,
        "PAN": smp.PAN,
        "MAnet": smp.MAnet,
        "Segformer": None,  # SegFormer 需要单独处理
    }

    if model_name == "Segformer":
        # SegFormer 由 transformers 库提供
        try:
            from transformers import SegformerForSemanticSegmentation

            id2label = {i: name for i, name in enumerate(config.CLASSES)}
            label2id = {name: i for i, name in enumerate(config.CLASSES)}

            model = SegformerForSemanticSegmentation.from_pretrained(
                f"nvidia/mit-{encoder_name.replace('mit-', '').lower()}",
                num_labels=classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
            return model
        except ImportError:
            raise ImportError(
                "SegFormer 需要 transformers 库: pip install transformers"
            )

    if model_name not in model_map:
        raise ValueError(
            f"不支持的模型: {model_name}。可选: {list(model_map.keys())}"
        )

    ModelClass = model_map[model_name]
    model = ModelClass(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=activation,
    )

    return model


def count_parameters(model: nn.Module) -> int:
    """计算模型可训练参数数量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_info(model: nn.Module):
    """打印模型结构和参数信息。"""
    total_params = count_parameters(model)
    print(f"\n{'='*50}")
    print(f"模型: {config.MODEL_NAME}")
    print(f"Backbone: {config.ENCODER_NAME}")
    print(f"类别数: {config.NUM_CLASSES}")
    print(f"可训练参数: {total_params / 1e6:.2f}M")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    # 快速测试模型构建
    model = build_model()
    print_model_info(model)

    # 测试前向传播
    dummy_input = torch.randn(2, 3, config.INPUT_HEIGHT, config.INPUT_WIDTH)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"输入 shape: {dummy_input.shape}")
    print(f"输出 shape: {output.shape}")
    print(f"期望输出 shape: (2, {config.NUM_CLASSES}, {config.INPUT_HEIGHT}, {config.INPUT_WIDTH})")
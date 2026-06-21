# MSD 手机屏幕缺陷分割 — 项目执行方案

## 一、任务总览

| 项 | 说明 |
|---|---|
| 任务类型 | 多类别（3类）语义分割 |
| 数据规模 | 训练 960 张，测试 240 张 |
| 分辨率 | 统一 1920 × 1080 |
| 评价指标 | Mean IoU（mIoU），类别级 IoU 取均值 |
| 提交格式 | CSV，每行 `id, rle`（空 mask 填 `0 0`） |
| 类别 | 0-Background, 1-Oil, 2-Stain, 3-Scratch |

核心挑战：

- 高分辨率图像（2K）对显存和推理速度的压力。
- 小样本（960 张）下的模型泛化。
- RGB 掩码 → 单通道标签的精确转换。
- 分割结果 → RLE 编码的正确性。

---

## 二、模块化设计（5 个核心模块 + 3 个辅助模块）

```
project_root/
├── config.py                 # 全局配置（路径、超参、类别定义）
├── data/
│   ├── dataset.py            # 模块 1: 数据加载 + 预处理 + 增强
│   ├── mask_converter.py     # 模块 2: RGB 掩码 → 单通道标签
│   └── split.py              # 模块 3: 训练/验证集划分
├── models/
│   ├── model.py              # 模块 4: 分割模型定义
│   └── loss.py               # 辅助: 损失函数
├── train.py                  # 模块 5: 训练循环 + 验证
├── inference.py              # 辅助: 推理 + 多尺度/滑窗预测
├── rle.py                    # 模块 6: Mask → RLE 编码
├── evaluate.py               # 模块 7: 本地 MIoU 评估
├── submit.py                 # 辅助: 生成提交 CSV
└── utils.py                  # 通用工具
```

---

## 三、各模块详细说明

### 模块 1：数据加载与预处理（`data/dataset.py`）

**职责**：读取图像与掩码，应用数据增强，输出模型可用的 tensor。

**关键点**：

- 图像：BGR → RGB，归一化到 [0,1] 或 ImageNet 均值/标准差。
- 掩码：调用模块 2 转为单通道 uint8（值域 0-3）。
- 数据增强（核心——数据量小必须增强）：
  - 空间变换：随机水平/垂直翻转、旋转 90° 倍数、随机缩放裁剪（需同步应用到 image 和 mask）。
  - 像素变换：亮度/对比度/饱和度抖动（**仅应用于 image**，mask 不变）。
  - 推荐库：`albumentations`（同步变换 image 和 mask 最方便）。
- DataLoader：`batch_size` 根据 GPU 显存设定（1080p 图像建议 4-8）。

**验证方式**：可视化一批 image-mask 叠加图，确认增强后对应关系正确。

---

### 模块 2：RGB 掩码转换（`data/mask_converter.py`）

**职责**：将 RGB 3 通道标注图转为单通道类别 ID 图。

**映射表**：

| 类别 | RGB | ID |
|---|---|---|
| Background | (0, 0, 0) | 0 |
| Oil（油污） | (128, 0, 0) | 1 |
| Stain（污渍） | (0, 128, 0) | 2 |
| Scratch（划痕） | (128, 128, 0) | 3 |

**实现方式（推荐）**：

```python
def rgb_to_mask(rgb_image, color_map):
    """向量化映射，比逐像素循环快两个数量级"""
    mask = np.zeros(rgb_image.shape[:2], dtype=np.uint8)
    for label_id, color in color_map.items():
        match = np.all(rgb_image == color, axis=-1)
        mask[match] = label_id
    return mask
```

**验证方式**：对几张 mask 统计各类别像素数，确保没有 ID=0 以外的重叠/漏检。

---

### 模块 3：训练/验证集划分（`data/split.py`）

**职责**：从 960 张训练集中划分训练/验证。

**推荐策略**：

- **分层划分（Stratified Split）**：先统计每张图像各类别像素占比，确保验证集中各类别分布与总体一致。
- **比例**：80/20（768 train / 192 val）或 85/15。
- **固定随机种子**：保证可复现。

**验证方式**：打印 train/val 各类别的总像素数和占比，确认分布接近。

---

### 模块 4：分割模型（`models/model.py`）

**职责**：定义语义分割网络。

**推荐 baseline 选择**：

| 模型 | 优点 | 缺点 |
|---|---|---|
| **U-Net（ResNet-50 backbone）** | 成熟稳定，小样本友好 | 参数量较大 |
| **DeepLabV3+（ResNet-50/101）** | 多尺度上下文，边界好 | 稍复杂 |
| **SegFormer（MiT-B0~B2）** | Transformer，高分辨率友好，速度快 | 需要更多调参 |
| **YOLOv8-seg** | 训练快，部署简单 | 分割精度可能不如专用模型 |

**建议策略**：

- 先用 `segmentation_models_pytorch` 库搭建 U-Net + EfficientNet-b3/ResNet-50 encoder，快速出 baseline。
- 根据 MIoU 瓶颈再换更强的 backbone 或 SegFormer。

**关键配置**：

- `in_channels=3`，`classes=4`（含 background）。
- 输入尺寸：可 resize 到 1024×576（保持 16:9 比例），或使用 1920×1080 的原图（需要大显存）。

**验证方式**：`torchsummary` 打印参数和输出 shape，确认输出通道=4。

---

### 模块 5：训练循环（`train.py`）

**职责**：完整的训练 + 验证流程。

**关键要素**：

1. **损失函数**：
   - 主损失：`CrossEntropyLoss`（自带 softmax）。
   - 可选辅助：`DiceLoss` 或 `FocalLoss`（缓解类别不平衡）。
   - 推荐组合：`0.5 * CE + 0.5 * Dice`。

2. **优化器与调度**：
   - `AdamW`，初始 lr=1e-4。
   - `CosineAnnealingLR` 或 `ReduceLROnPlateau`。
   - 建议 warmup 3-5 个 epoch。

3. **评估指标**（每个 epoch 验证后计算）：
   - MIoU（调用模块 7）。
   - 每类 IoU，便于发现哪一类缺陷分割最差。

4. **训练循环骨架**：

   ```python
   for epoch in range(epochs):
       train_one_epoch()
       val_miou = validate()
       save_checkpoint() if best
       scheduler.step()
   ```

5. **过拟合防御**：
   - 早停（patience=15-20 epochs）。
   - 强数据增强（Cutout、GridDistortion）。
   - Label Smoothing（0.05-0.1）。

**验证方式**：训练日志中 loss 应逐步下降，val MIoU 应稳定上升。

---

### 模块 6：RLE 编码（`rle.py`）

**职责**：将模型预测的 mask → RLE 字符串。

**RLE 规则**：

- 格式：`起始位置 连续长度 起始位置 连续长度 ...`
- 像素编号：从 1 开始，按行扫描（row-major）。
- 空 mask：`0 0`。

**实现**：

```python
def mask_to_rle(mask: np.ndarray) -> str:
    """mask: 0/1 二值图，展平为行优先 1D"""
    pixels = mask.flatten(order='C')  # row-major
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    if len(runs) == 0:
        return "0 0"
    return " ".join(map(str, runs))
```

**⚠️ 关键注意**：

- RLE 的起始位置是 **1-indexed**，不是 0-indexed。上述实现已处理（`+1`）。
- 行优先匹配：`order='C'` 对应逐行扫描。
- 务必验证：取一张有标注的图，将 mask 编码后再解码，与原始 mask 完全一致。

**验证方式**：编写 `rle_decode` 函数，encode → decode 后与原 mask 逐像素比对，准确率 100%。

---

### 模块 7：本地 MIoU 评估（`evaluate.py`）

**职责**：在验证集上计算 MIoU，与竞赛评分一致。

**公式回顾**：

```
IoU_c = TP_c / (TP_c + FP_c + FN_c)
MIoU = (IoU_1 + IoU_2 + IoU_3) / 3   （不含 background）
```

**实现要点**：

- 用 `sklearn.metrics.confusion_matrix` 或手动计算混淆矩阵。
- background（类别 0）不参与 MIoU 计算，但会影响 FP/FN。
- 建议同时输出每类 IoU 供调优参考。

**验证方式**：构造已知 TP/FP/FN 的极端 case，检查计算结果。

---

### 辅助模块：推理（`inference.py`）

**职责**：对测试集图像生成预测 mask。

**高分辨率策略**（显存不够时）：

1. **Resize 推理**：缩放到模型输入尺寸后推理，再 resize 回 1920×1080（简单但可能损失细节）。
2. **滑动窗口**：1920×1080 切分为多个重叠 patch，推理后拼接（更精确但慢）。
3. **全图推理**：显存充足时直接 1920×1080 推理（最快）。

**建议**：先试全图推理，OOM 则切分为 2×2 的 960×540 重叠 patches。

---

### 辅助模块：生成提交（`submit.py`）

**职责**：遍历测试集预测结果，生成标准 CSV。

**流程**：

```python
for each test_image:
    pred_mask = inference(image)          # shape: (4, H, W)
    for class_id in [1, 2, 3]:
        binary_mask = (pred_mask == class_id)
        rle_str = mask_to_rle(binary_mask)
        write_row(f"{img_id}_{class_id}", rle_str)
```

---

## 四、执行步骤（6 个阶段）

| 阶段 | 内容 | 产出物 | 预计时间 |
|---|---|---|---|
| **Phase 1** | 环境搭建 + 数据探索 | 可运行的 dataset 加载脚本 | 0.5 天 |
| **Phase 2** | 掩码转换 + 可视化验证 | 确认 RGB→ID 转换正确 | 0.5 天 |
| **Phase 3** | Baseline 模型 + 训练 | 首个 U-Net 模型，MIoU > 0.3 | 1 天 |
| **Phase 4** | RLE 编码 + 提交流程 | 生成第一版提交文件 | 0.5 天 |
| **Phase 5** | 模型优化迭代 | MIoU 逐步提升 | 2-3 天 |
| **Phase 6** | 最终推理 + 提交 | 最终 CSV | 0.5 天 |

---

## 五、验证策略（多层验证）

| 层级 | 验证内容 | 方法 |
|---|---|---|
| L1 数据层 | RGB→ID 转换无误 | 可视化叠加图 + 像素统计 |
| L2 数据层 | 增强后 img-mask 对齐 | 随机抽取增强后的 pair 目检 |
| L3 模型层 | 模型输出 shape 正确 | `print(output.shape)` → (B,4,H,W) |
| L4 训练层 | loss 收敛、无 NaN | TensorBoard 监控 |
| L5 评估层 | 本地 val MIoU 合理 | 对比同类任务 benchmark |
| L6 编码层 | RLE encode→decode 100% | 单元测试所有 mask |
| L7 提交层 | 提交文件格式正确 | 检查列名(id, rle)、行列数、无 NaN/空值 |

---

## 六、优化路线图（按优先级）

1. **Backbone 升级**：EfficientNet → ResNet-101 → ConvNeXt。
2. **损失函数**：CE → CE+Dice → CE+Dice+Focal。
3. **多尺度训练/推理**：随机缩放输入尺寸，TTA（水平翻转）。
4. **针对难分类别**：若某类 IoU 明显偏低，增加该类在损失中的权重。
5. **伪标签**：用当前最佳模型在测试集上生成伪标签，加入训练（半监督）。
6. **集成**：多个模型的 softmax 结果取平均再 argmax。

---

## 七、技术栈建议

```text
Python 3.10+
PyTorch 2.x + CUDA 12.x
segmentation-models-pytorch  # 快速搭建分割模型
albumentations               # 数据增强
opencv-python                # 图像读取/写入
pandas                       # CSV 处理
tqdm                         # 进度条
tensorboard                  # 训练监控
```

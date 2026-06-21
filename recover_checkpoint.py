"""
紧急恢复脚本：从损坏的 best_model.pth 中提取模型权重
绕过 torch.load 的 ZIP 解析器，直接用 Python zipfile + pickle 读取。
"""

import zipfile
import pickle
import io
import torch
from pathlib import Path

SRC = Path(r"C:\Users\26228\Desktop\小学期\outputs\checkpoints\best_model.pth")
DST = Path(r"C:\Users\26228\Desktop\小学期\outputs\checkpoints\best_model_recovered.pth")

print(f"源文件: {SRC}")
print(f"文件大小: {SRC.stat().st_size / (1024*1024):.1f} MB")

with zipfile.ZipFile(SRC, 'r') as zf:
    # 1. 读取主 pickle
    pkl_bytes = zf.read('best_model/data.pkl')
    print(f"data.pkl: {len(pkl_bytes):,} bytes")

    # 2. 重建存储（tensor storage）
    storages = {}
    tensor_entries = [n for n in zf.namelist()
                      if n.startswith('best_model/data/') and n != 'best_model/data.pkl']
    print(f"Tensor 条目数: {len(tensor_entries)}")

    for name in tensor_entries:
        idx = int(name.split('/')[-1])
        raw = zf.read(name)
        # PyTorch tensor 存储格式：前面可能有 header
        storages[idx] = raw

    # 3. 用自定义 unpickler 重建 state_dict
    # PyTorch 的 pickle 文件使用 persistent_load 来引用外部存储
    class TorchUnpickler(pickle.Unpickler):
        def __init__(self, f, storages_dict):
            super().__init__(f)
            self.storages = storages_dict

        def persistent_load(self, pid):
            # pid 格式: ('storage', dtype, key, device, size)
            if isinstance(pid, tuple) and pid[0] == 'storage':
                dtype_str, storage_key, device, numel = pid[1:]
                key = int(storage_key) if isinstance(storage_key, str) else storage_key
                if key in self.storages:
                    data = self.storages[key]
                    # 从原始字节还原 tensor
                    t = torch.frombuffer(bytearray(data), dtype=getattr(torch, dtype_str))
                    return t[:numel]
                raise KeyError(f"Storage key {key} not found")
            return pid

    unpickler = TorchUnpickler(io.BytesIO(pkl_bytes), storages)
    checkpoint = unpickler.load()

print(f"\n✓ 恢复成功!")
print(f"checkpoint 类型: {type(checkpoint)}")

if isinstance(checkpoint, dict):
    print(f"keys: {list(checkpoint.keys())}")
    model_sd = checkpoint.get("model_state_dict")
    if model_sd:
        param_count = sum(p.numel() for p in model_sd.values())
        print(f"model_state_dict 参数数: {len(model_sd)}, 总元素: {param_count:,}")

    # 保存为干净的 checkpoint
    torch.save(checkpoint, str(DST))
    print(f"\n✓ 已保存恢复的 checkpoint 到: {DST}")
    print(f"   文件大小: {DST.stat().st_size / (1024*1024):.1f} MB")

    # 验证恢复的文件可读
    print("\n验证恢复文件...")
    test_load = torch.load(str(DST), map_location='cpu', weights_only=False)
    print(f"✓ torch.load 验证通过!")
else:
    print("⚠️ checkpoint 不是 dict 格式")

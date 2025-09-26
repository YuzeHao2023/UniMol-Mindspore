#!/usr/bin/env python3
"""
测试MindSpore split操作
"""

import mindspore as ms
import mindspore.ops as ops

# 设置动态图模式
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

# 创建测试张量
x = ms.Tensor([[1, 2, 3, 4, 5, 6]], dtype=ms.float32)  # shape: (1, 6)
print(f"原始张量: {x}, shape: {x.shape}")

# 测试split
try:
    split_size = x.shape[-1] // 3  # 2
    print(f"split_size: {split_size}")
    
    # 方法1: 使用split_size
    result1 = ops.split(x, split_size, axis=-1)
    print(f"方法1结果: {result1}")
    print(f"结果类型: {type(result1)}")
    
    if isinstance(result1, (list, tuple)):
        print(f"结果长度: {len(result1)}")
        for i, r in enumerate(result1):
            print(f"  部分{i}: {r}")
        
        # 尝试解包
        a, b, c = result1
        print(f"解包成功: a={a}, b={b}, c={c}")
    
except Exception as e:
    print(f"方法1失败: {e}")

# 测试不同的参数
try:
    # 方法2: 使用sections列表
    result2 = ops.split(x, [2, 2, 2], axis=-1)
    print(f"方法2结果: {result2}")
    
except Exception as e:
    print(f"方法2失败: {e}") 
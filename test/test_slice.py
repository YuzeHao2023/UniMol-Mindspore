#!/usr/bin/env python3
import mindspore as ms
ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")

# 测试切片
x = ms.Tensor([[1, 2, 3, 4, 5, 6]], dtype=ms.float32)
print(f"原始: {x}")

embed_dim = x.shape[-1] // 3  # 2
q = x[..., :embed_dim]
k = x[..., embed_dim:2*embed_dim] 
v = x[..., 2*embed_dim:]

print(f"q: {q}")
print(f"k: {k}")  
print(f"v: {v}")
print("切片测试成功！") 
#!/usr/bin/env python3
"""
简化的UniMol调试脚本
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def debug_unimol():
    """调试UniMol零输出问题"""
    print("🔍 UniMol零输出调试")
    print("=" * 30)
    
    # 添加路径
    project_root = Path(__file__).parent.absolute()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "unicore"))
    sys.path.insert(0, str(project_root / "unimol"))
    
    import mindspore as ms
    from mindspore import nn
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    # 测试数据
    src_tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int32)
    
    # 1. 测试嵌入层
    print("1️⃣ 测试嵌入层:")
    embed_layer = nn.Embedding(122, 32, padding_idx=0)
    ms_tokens = ms.Tensor(src_tokens)
    
    embed_output = embed_layer(ms_tokens)
    embed_mean = float(embed_output.mean())
    embed_std = float(embed_output.std())
    
    print(f"   形状: {embed_output.shape}")
    print(f"   均值: {embed_mean:.6f}")
    print(f"   标准差: {embed_std:.6f}")
    
    if embed_std < 1e-6:
        print("   ❌ 嵌入层输出几乎为0")
        
        # 检查权重
        weight_std = float(embed_layer.embedding_table.std())
        print(f"   嵌入权重标准差: {weight_std:.6f}")
        
        if weight_std < 1e-6:
            print("   ❌ 嵌入权重未正确初始化")
            # 手动初始化
            embed_layer.embedding_table.set_data(
                ms.Tensor(np.random.normal(0, 0.1, (122, 32)), dtype=ms.float32)
            )
            embed_output = embed_layer(ms_tokens)
            print(f"   重新初始化后标准差: {float(embed_output.std()):.6f}")
        else:
            print("   权重正常，可能是padding导致的")
    else:
        print("   ✅ 嵌入层正常")
    
    # 2. 检查padding影响
    print("\n2️⃣ 检查padding影响:")
    non_padding_mask = (src_tokens != 0)
    print(f"   非padding位置数量: {np.sum(non_padding_mask)}")
    
    if np.sum(non_padding_mask) == 0:
        print("   ❌ 所有位置都是padding")
    else:
        # 只看非padding位置的统计
        embed_np = embed_output.asnumpy()
        non_padding_values = embed_np[non_padding_mask]
        if len(non_padding_values) > 0:
            print(f"   非padding位置均值: {np.mean(non_padding_values):.6f}")
            print(f"   非padding位置标准差: {np.std(non_padding_values):.6f}")
        
        # 检查padding位置是否为0
        padding_values = embed_np[~non_padding_mask]
        if len(padding_values) > 0:
            padding_max = np.max(np.abs(padding_values))
            print(f"   padding位置最大绝对值: {padding_max:.6f}")
            if padding_max < 1e-6:
                print("   ✅ padding位置正确置零")
            else:
                print("   ❌ padding位置未正确置零")
    
    # 3. 测试LayerNorm
    print("\n3️⃣ 测试LayerNorm:")
    layer_norm = nn.LayerNorm((32,))
    norm_output = layer_norm(embed_output)
    
    norm_mean = float(norm_output.mean())
    norm_std = float(norm_output.std())
    
    print(f"   LayerNorm输出均值: {norm_mean:.6f}")
    print(f"   LayerNorm输出标准差: {norm_std:.6f}")
    
    if norm_std < 1e-6:
        print("   ❌ LayerNorm输出异常")
        
        # 检查LayerNorm参数
        gamma_std = float(layer_norm.gamma.std())
        beta_mean = float(layer_norm.beta.mean())
        
        print(f"   gamma标准差: {gamma_std:.6f}")
        print(f"   beta均值: {beta_mean:.6f}")
        
    else:
        print("   ✅ LayerNorm正常")
    
    # 4. 最终诊断
    print("\n🎯 诊断结果:")
    
    if embed_std < 1e-6:
        print("❌ 主要问题：嵌入层输出为零")
        print("💡 可能原因：")
        print("   - 权重初始化问题")
        print("   - padding处理错误")
        print("   - 输入tokens全为padding")
    elif norm_std < 1e-6:
        print("❌ 主要问题：LayerNorm输出为零")
        print("💡 可能原因：")
        print("   - LayerNorm参数初始化问题")
        print("   - 输入方差过小")
    else:
        print("✅ 基础组件正常，问题可能在后续层")
        print("💡 建议：")
        print("   - 检查注意力层")
        print("   - 检查残差连接")
        print("   - 检查激活函数")

def main():
    debug_unimol()

if __name__ == "__main__":
    main() 
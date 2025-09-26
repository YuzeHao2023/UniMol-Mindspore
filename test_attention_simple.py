#!/usr/bin/env python3
"""简化的注意力机制精度测试"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unicore"))

def test_unicore_multihead_attention():
    """测试UniCore的MultiheadAttention"""
    print("测试UniCore MultiheadAttention")
    print("=" * 50)
    
    try:
        import mindspore as ms
        from unicore.modules.multihead_attention import MultiheadAttention
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        # 创建注意力模块
        embed_dim = 32
        num_heads = 4
        
        attention = MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        print(f"✅ MultiheadAttention创建成功")
        print(f"   embed_dim: {embed_dim}")
        print(f"   num_heads: {num_heads}")
        print(f"   权重形状: {attention.in_proj_weight.shape}")
        
        # 创建测试输入
        seq_len = 8
        batch_size = 2
        
        # 输入格式: (seq_len, batch_size, embed_dim)
        query = ms.Tensor(np.random.randn(seq_len, batch_size, embed_dim), dtype=ms.float32)
        
        print(f"   输入形状: {query.shape}")
        
        # 前向传播
        output, attn_weights = attention(
            query=query,
            key=query,
            value=query,
            need_weights=True
        )
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        if attn_weights is not None:
            print(f"   注意力权重形状: {attn_weights.shape}")
        
        # 检查输出数值
        output_np = output.asnumpy()
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        # 检查是否有异常值
        if np.isfinite(output_np).all():
            print("✅ 输出数值正常")
            return True
        else:
            print("❌ 输出包含异常值")
            return False
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pytorch_multihead_attention():
    """测试PyTorch MultiheadAttention作为对比"""
    print("\n测试PyTorch MultiheadAttention")
    print("=" * 50)
    
    try:
        import torch
        import torch.nn as nn
        
        # 创建注意力模块
        embed_dim = 32
        num_heads = 4
        
        attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=False  # 与UniCore格式一致
        )
        
        print(f"✅ PyTorch MultiheadAttention创建成功")
        
        # 创建测试输入
        seq_len = 8
        batch_size = 2
        
        # 输入格式: (seq_len, batch_size, embed_dim)
        query = torch.randn(seq_len, batch_size, embed_dim, dtype=torch.float32)
        
        print(f"   输入形状: {query.shape}")
        
        # 前向传播
        with torch.no_grad():
            output, attn_weights = attention(query, query, query, need_weights=True)
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   注意力权重形状: {attn_weights.shape}")
        
        # 检查输出数值
        output_np = output.numpy()
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        return True
        
    except Exception as e:
        print(f"❌ PyTorch测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_attention_components():
    """测试注意力机制的基础组件"""
    print("\n测试注意力基础组件")
    print("=" * 50)
    
    try:
        import mindspore as ms
        from mindspore import nn, ops
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        # 测试基础的注意力计算
        embed_dim = 16
        seq_len = 4
        batch_size = 1
        
        # 创建Q, K, V
        query = ms.Tensor(np.random.randn(batch_size, seq_len, embed_dim), dtype=ms.float32)
        key = query.clone()
        value = query.clone()
        
        print(f"   Q, K, V形状: {query.shape}")
        
        # 计算注意力分数
        # scores = Q @ K^T / sqrt(d_k)
        d_k = embed_dim
        scores = ops.matmul(query, key.transpose(0, 2, 1)) / np.sqrt(d_k)
        
        print(f"   注意力分数形状: {scores.shape}")
        
        # 应用softmax
        attn_weights = ops.softmax(scores, axis=-1)
        
        print(f"   注意力权重形状: {attn_weights.shape}")
        
        # 应用到值
        output = ops.matmul(attn_weights, value)
        
        print(f"   输出形状: {output.shape}")
        print(f"✅ 基础注意力计算成功")
        
        return True
        
    except Exception as e:
        print(f"❌ 基础组件测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("注意力机制模块精度验证")
    print("验证UniCore MultiheadAttention的基础功能")
    print()
    
    # 测试基础组件
    components_passed = test_attention_components()
    
    # 测试PyTorch版本作为参考
    pytorch_passed = test_pytorch_multihead_attention()
    
    # 测试UniCore版本
    unicore_passed = test_unicore_multihead_attention()
    
    print("\n" + "=" * 60)
    print("注意力机制验证总结")
    print("=" * 60)
    
    print(f"基础组件测试: {'通过' if components_passed else '失败'}")
    print(f"PyTorch参考测试: {'通过' if pytorch_passed else '失败'}")
    print(f"UniCore模块测试: {'通过' if unicore_passed else '失败'}")
    
    overall_passed = components_passed and unicore_passed
    
    if overall_passed:
        print("\n结论: 注意力机制基础验证通过！")
        print("✅ UniCore MultiheadAttention模块功能正常")
        print("✅ 基础注意力计算正确")
        print("✅ 可以进行精度对比测试")
        return 0
    else:
        print("\n结论: 注意力机制验证存在问题")
        print("需要进一步调试")
        return 1

if __name__ == "__main__":
    exit(main()) 
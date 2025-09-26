#!/usr/bin/env python3
"""
MultiHeadAttention精度对齐测试
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

def create_same_attention_weights(embed_dim, num_heads):
    """创建相同的注意力权重"""
    # 为了简化，我们创建简单的权重
    np.random.seed(42)
    
    # in_proj权重 (3*embed_dim, embed_dim) - 包含Q,K,V的权重
    in_proj_weight = np.random.normal(0, 0.02, (3 * embed_dim, embed_dim)).astype(np.float32)
    in_proj_bias = np.random.normal(0, 0.01, (3 * embed_dim,)).astype(np.float32)
    
    # out_proj权重
    out_proj_weight = np.random.normal(0, 0.02, (embed_dim, embed_dim)).astype(np.float32)
    out_proj_bias = np.random.normal(0, 0.01, (embed_dim,)).astype(np.float32)
    
    return {
        'in_proj_weight': in_proj_weight,
        'in_proj_bias': in_proj_bias,
        'out_proj_weight': out_proj_weight,
        'out_proj_bias': out_proj_bias
    }

def test_multihead_attention():
    """测试MultiHeadAttention"""
    print("=== 测试MultiHeadAttention ===")
    
    try:
        # MindSpore
        import mindspore as ms
        from unicore.modules.multihead_attention import SelfMultiheadAttention
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # PyTorch
        import torch
        import torch.nn as nn
        torch.manual_seed(42)
        
        # 参数
        embed_dim = 64
        num_heads = 4
        seq_len = 8
        batch_size = 2
        
        # 创建相同的权重
        weights = create_same_attention_weights(embed_dim, num_heads)
        
        # MindSpore版本
        ms_attn = SelfMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,  # 关闭dropout以便比较
            bias=True,
            scaling_factor=1
        )
        
        # 设置权重
        ms_attn.in_proj.weight.set_data(ms.Tensor(weights['in_proj_weight']))
        ms_attn.in_proj.bias.set_data(ms.Tensor(weights['in_proj_bias']))
        ms_attn.out_proj.weight.set_data(ms.Tensor(weights['out_proj_weight']))
        ms_attn.out_proj.bias.set_data(ms.Tensor(weights['out_proj_bias']))
        
        # PyTorch版本
        torch_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            add_bias_kv=False,
            add_zero_attn=False,
            batch_first=True  # 重要：设置batch_first=True
        )
        
        # 设置相同的权重
        torch_attn.in_proj_weight.data = torch.from_numpy(weights['in_proj_weight'])
        torch_attn.in_proj_bias.data = torch.from_numpy(weights['in_proj_bias'])
        torch_attn.out_proj.weight.data = torch.from_numpy(weights['out_proj_weight'])
        torch_attn.out_proj.bias.data = torch.from_numpy(weights['out_proj_bias'])
        
        # 测试输入
        np.random.seed(123)
        input_data = np.random.normal(0, 1, (batch_size, seq_len, embed_dim)).astype(np.float32)
        
        # MindSpore前向传播
        ms_input = ms.Tensor(input_data)
        ms_output, ms_attn_weights, ms_attn = ms_attn(ms_input, return_attn=True)
        
        # PyTorch前向传播
        torch_input = torch.from_numpy(input_data)
        torch_output, torch_attn_weights = torch_attn(torch_input, torch_input, torch_input)
        
        # 比较输出
        ms_output_np = ms_output.asnumpy()
        torch_output_np = torch_output.detach().numpy()
        
        max_diff = np.max(np.abs(ms_output_np - torch_output_np))
        mean_diff = np.mean(np.abs(ms_output_np - torch_output_np))
        
        print(f"输出最大误差: {max_diff:.2e}")
        print(f"输出平均误差: {mean_diff:.2e}")
        print(f"MindSpore输出形状: {ms_output_np.shape}")
        print(f"PyTorch输出形状: {torch_output_np.shape}")
        print(f"MindSpore输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        print(f"PyTorch输出统计: 均值={np.mean(torch_output_np):.6f}, 标准差={np.std(torch_output_np):.6f}")
        
        # 比较注意力权重
        if ms_attn_weights is not None and torch_attn_weights is not None:
            ms_attn_np = ms_attn_weights.asnumpy()
            torch_attn_np = torch_attn_weights.detach().numpy()
            
            print(f"MindSpore注意力权重形状: {ms_attn_np.shape}")
            print(f"PyTorch注意力权重形状: {torch_attn_np.shape}")
            
            # 如果形状不同，跳过注意力权重比较
            if ms_attn_np.shape != torch_attn_np.shape:
                print("⚠️  注意力权重形状不匹配，跳过比较")
            else:
                attn_max_diff = np.max(np.abs(ms_attn_np - torch_attn_np))
                print(f"注意力权重最大误差: {attn_max_diff:.2e}")
        
        # 判断是否通过
        tolerance = 1e-3  # 注意力机制可能有更大的数值误差
        if max_diff < tolerance:
            print("✅ MultiHeadAttention精度测试通过")
            return True
        else:
            print(f"❌ MultiHeadAttention精度测试失败 (阈值: {tolerance:.2e})")
            return False
            
    except Exception as e:
        print(f"❌ MultiHeadAttention测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_simple_attention_components():
    """测试注意力机制的基本组件"""
    print("\n=== 测试注意力基本组件 ===")
    
    try:
        import mindspore as ms
        import torch
        
        # 测试QKV分割
        embed_dim = 12  # 小一点便于调试
        batch_size = 2
        seq_len = 4
        
        # 创建测试数据
        np.random.seed(42)
        qkv_data = np.random.normal(0, 1, (batch_size, seq_len, 3 * embed_dim)).astype(np.float32)
        
        # MindSpore版本 - 使用切片
        ms_qkv = ms.Tensor(qkv_data)
        ms_q = ms_qkv[..., :embed_dim]
        ms_k = ms_qkv[..., embed_dim:2*embed_dim]
        ms_v = ms_qkv[..., 2*embed_dim:]
        
        # PyTorch版本 - 使用chunk
        torch_qkv = torch.from_numpy(qkv_data)
        torch_q, torch_k, torch_v = torch_qkv.chunk(3, dim=-1)
        
        # 比较Q, K, V
        q_diff = np.max(np.abs(ms_q.asnumpy() - torch_q.numpy()))
        k_diff = np.max(np.abs(ms_k.asnumpy() - torch_k.numpy()))
        v_diff = np.max(np.abs(ms_v.asnumpy() - torch_v.numpy()))
        
        print(f"Q分割误差: {q_diff:.2e}")
        print(f"K分割误差: {k_diff:.2e}")
        print(f"V分割误差: {v_diff:.2e}")
        
        if max(q_diff, k_diff, v_diff) < 1e-6:
            print("✅ QKV分割测试通过")
            return True
        else:
            print("❌ QKV分割测试失败")
            return False
            
    except Exception as e:
        print(f"❌ 基本组件测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🚀 开始MultiHeadAttention精度对齐测试\n")
    
    results = []
    results.append(test_simple_attention_components())
    results.append(test_multihead_attention())
    
    print("\n" + "="*50)
    print("📊 MultiHeadAttention测试总结")
    print("="*50)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 MultiHeadAttention精度测试通过！")
        return 0
    else:
        print("❌ 部分测试失败，需要进一步调试")
        return 1

if __name__ == "__main__":
    exit(main()) 
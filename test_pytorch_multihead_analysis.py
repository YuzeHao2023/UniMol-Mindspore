#!/usr/bin/env python3
"""
分析PyTorch MultiheadAttention的具体行为，为MindSpore实现提供参考
"""

import torch
import torch.nn as nn
import numpy as np

def analyze_pytorch_multihead_attention():
    """详细分析PyTorch MultiheadAttention的行为"""
    print("🔍 分析PyTorch MultiheadAttention")
    print("=" * 50)
    
    # 设置参数
    embed_dim = 32
    num_heads = 4
    seq_len = 6
    batch_size = 2
    
    # 创建测试数据
    torch.manual_seed(42)
    input_data = torch.randn(seq_len, batch_size, embed_dim)
    
    print(f"输入数据形状: {input_data.shape} (seq_len, batch_size, embed_dim)")
    
    # 创建MultiheadAttention
    mha = nn.MultiheadAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.0,
        batch_first=False  # 重要：seq_len在第一维
    )
    
    # 固定权重以便复现
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(mha.in_proj_weight)
        torch.nn.init.zeros_(mha.in_proj_bias)
        torch.nn.init.xavier_uniform_(mha.out_proj.weight)
        torch.nn.init.zeros_(mha.out_proj.bias)
    
    print(f"\n📊 权重信息:")
    print(f"in_proj_weight形状: {mha.in_proj_weight.shape}")
    print(f"in_proj_bias形状: {mha.in_proj_bias.shape}")
    print(f"out_proj.weight形状: {mha.out_proj.weight.shape}")
    print(f"out_proj.bias形状: {mha.out_proj.bias.shape}")
    
    # 前向传播
    with torch.no_grad():
        output, attn_weights = mha(input_data, input_data, input_data, need_weights=True)
    
    print(f"\n📈 输出信息:")
    print(f"输出形状: {output.shape}")
    print(f"输出统计: 均值={output.mean():.6f}, 标准差={output.std():.6f}")
    print(f"注意力权重形状: {attn_weights.shape}")
    print(f"注意力权重统计: 均值={attn_weights.mean():.6f}, 标准差={attn_weights.std():.6f}")
    print(f"权重归一化检查: {torch.allclose(attn_weights.sum(dim=-1), torch.ones_like(attn_weights.sum(dim=-1)), atol=1e-6)}")
    
    # 手动实现自注意力来验证
    print(f"\n🔧 手动实现验证:")
    head_dim = embed_dim // num_heads
    scaling = head_dim ** -0.5
    
    # 获取QKV
    qkv = torch.matmul(input_data, mha.in_proj_weight.t()) + mha.in_proj_bias
    q, k, v = qkv.chunk(3, dim=-1)
    
    print(f"QKV形状: Q={q.shape}, K={k.shape}, V={v.shape}")
    
    # Reshape for multi-head
    q = q.view(seq_len, batch_size, num_heads, head_dim).transpose(1, 2)  # (seq_len, num_heads, batch_size, head_dim)
    k = k.view(seq_len, batch_size, num_heads, head_dim).transpose(1, 2)
    v = v.view(seq_len, batch_size, num_heads, head_dim).transpose(1, 2)
    
    print(f"重塑后QKV形状: Q={q.shape}, K={k.shape}, V={v.shape}")
    
    # 注意：PyTorch的MultiheadAttention内部使用不同的维度排列
    # 让我们检查实际的内部计算
    
    return {
        'input_data': input_data,
        'output': output,
        'attn_weights': attn_weights,
        'weights': {
            'in_proj_weight': mha.in_proj_weight,
            'in_proj_bias': mha.in_proj_bias,
            'out_proj_weight': mha.out_proj.weight,
            'out_proj_bias': mha.out_proj.bias
        },
        'params': {
            'embed_dim': embed_dim,
            'num_heads': num_heads,
            'seq_len': seq_len,
            'batch_size': batch_size
        }
    }

if __name__ == "__main__":
    result = analyze_pytorch_multihead_attention()
    
    print(f"\n💾 保存分析结果...")
    torch.save(result, 'pytorch_mha_analysis.pt')
    print(f"✅ 结果已保存到 pytorch_mha_analysis.pt") 
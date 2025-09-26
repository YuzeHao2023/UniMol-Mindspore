#!/usr/bin/env python3
"""
调试UniMol输出全为0的问题
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def debug_unimol_step_by_step():
    """逐步调试UniMol各个组件"""
    print("🔍 UniMol逐步调试")
    print("=" * 40)
    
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
    batch_size = 2
    max_atoms = 4
    embed_dim = 32
    
    src_tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int32)
    src_distance = np.array([
        [[0.0, 1.5, 2.0, 0.0],
         [1.5, 0.0, 1.8, 0.0], 
         [2.0, 1.8, 0.0, 0.0],
         [0.0, 0.0, 0.0, 0.0]],
        [[0.0, 1.2, 0.0, 0.0],
         [1.2, 0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0, 0.0],
         [0.0, 0.0, 0.0, 0.0]]
    ], dtype=np.float32)
    src_edge_type = np.zeros((batch_size, max_atoms, max_atoms), dtype=np.int32)
    
    # 1. 测试嵌入层
    print("1️⃣ 测试嵌入层:")
    embed_layer = nn.Embedding(122, embed_dim, padding_idx=0)
    ms_tokens = ms.Tensor(src_tokens)
    
    embed_output = embed_layer(ms_tokens)
    print(f"   嵌入输出形状: {embed_output.shape}")
    print(f"   嵌入输出统计: 均值={float(embed_output.mean()):.6f}, 标准差={float(embed_output.std()):.6f}")
    
    if embed_output.std() < 1e-6:
        print("   ❌ 嵌入层输出几乎为0，检查初始化")
        # 手动初始化
        embed_layer.embedding_table.set_data(
            ms.Tensor(np.random.normal(0, 0.1, (122, embed_dim)), dtype=ms.float32)
        )
        embed_output = embed_layer(ms_tokens)
        print(f"   重新初始化后: 均值={float(embed_output.mean()):.6f}, 标准差={float(embed_output.std()):.6f}")
    else:
        print("   ✅ 嵌入层正常")
    
    # 2. 测试LayerNorm
    print("\n2️⃣ 测试LayerNorm:")
    layer_norm = nn.LayerNorm((embed_dim,))
    norm_output = layer_norm(embed_output)
    print(f"   LayerNorm输出统计: 均值={float(norm_output.mean()):.6f}, 标准差={float(norm_output.std()):.6f}")
    
    if norm_output.std() < 1e-6:
        print("   ❌ LayerNorm输出异常")
    else:
        print("   ✅ LayerNorm正常")
    
    # 3. 测试GaussianLayer
    print("\n3️⃣ 测试GaussianLayer:")
    try:
        from unimol.models.unimol import GaussianLayer
        
        gaussian_layer = GaussianLayer(K=128, edge_types=1024)
        ms_distance = ms.Tensor(src_distance)
        ms_edge_type = ms.Tensor(src_edge_type)
        
        gaussian_output = gaussian_layer(ms_distance, ms_edge_type)
        print(f"   Gaussian输出形状: {gaussian_output.shape}")
        print(f"   Gaussian输出统计: 均值={gaussian_output.mean():.6f}, 标准差={gaussian_output.std():.6f}")
        
        if gaussian_output.std() < 1e-6:
            print("   ❌ GaussianLayer输出异常")
        else:
            print("   ✅ GaussianLayer正常")
            
    except Exception as e:
        print(f"   ❌ GaussianLayer测试失败: {e}")
    
    # 4. 测试MultiheadAttention
    print("\n4️⃣ 测试MultiheadAttention:")
    try:
        from unicore.modules.multihead_attention import SelfMultiheadAttention
        
        attention = SelfMultiheadAttention(embed_dim, num_heads=2, dropout=0.0)
        
        # 输入格式转换
        attn_input = norm_output.swapaxes(0, 1)  # (seq, batch, embed)
        attn_output = attention(attn_input, return_attn=False)
        
        print(f"   Attention输出形状: {attn_output.shape}")
        print(f"   Attention输出统计: 均值={attn_output.mean():.6f}, 标准差={attn_output.std():.6f}")
        
        if attn_output.std() < 1e-6:
            print("   ❌ MultiheadAttention输出异常")
        else:
            print("   ✅ MultiheadAttention正常")
            
    except Exception as e:
        print(f"   ❌ MultiheadAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 5. 测试完整的TransformerEncoderLayer
    print("\n5️⃣ 测试TransformerEncoderLayer:")
    try:
        from unicore.modules.transformer_encoder_layer import TransformerEncoderLayer
        
        encoder_layer = TransformerEncoderLayer(
            embed_dim=embed_dim,
            ffn_embed_dim=64,
            attention_heads=2,
            dropout=0.0,
            activation_fn='gelu'
        )
        
        encoder_input = norm_output.swapaxes(0, 1)  # (seq, batch, embed)
        encoder_output = encoder_layer(encoder_input)
        
        print(f"   Encoder层输出形状: {encoder_output.shape}")
        print(f"   Encoder层输出统计: 均值={encoder_output.mean():.6f}, 标准差={encoder_output.std():.6f}")
        
        if encoder_output.std() < 1e-6:
            print("   ❌ TransformerEncoderLayer输出异常")
        else:
            print("   ✅ TransformerEncoderLayer正常")
            
    except Exception as e:
        print(f"   ❌ TransformerEncoderLayer测试失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("🎯 UniMol零输出问题调试")
    print()
    
    debug_unimol_step_by_step()
    
    print(f"\n💡 调试建议:")
    print("1. 检查权重初始化是否正确")
    print("2. 确认padding mask是否正确应用")
    print("3. 验证激活函数是否正常工作")
    print("4. 检查残差连接是否正确")

if __name__ == "__main__":
    main() 
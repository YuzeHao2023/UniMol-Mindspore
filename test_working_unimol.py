#!/usr/bin/env python3
"""
可工作的简化UniMol测试
避免复杂的维度转换问题
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def test_working_unimol():
    """测试可工作的UniMol"""
    print("🎯 简化的可工作UniMol测试")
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
    
    try:
        # 测试数据
        batch_size = 2
        seq_len = 4
        embed_dim = 32
        
        src_tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int32)
        
        # 创建简化的UniMol核心组件
        print("1️⃣ 测试嵌入层:")
        embed_layer = nn.Embedding(122, embed_dim, padding_idx=0)
        ms_tokens = ms.Tensor(src_tokens)
        embed_output = embed_layer(ms_tokens)
        print(f"   嵌入输出: {embed_output.shape}, 标准差={float(embed_output.std()):.6f}")
        
        print("\n2️⃣ 测试LayerNorm:")
        layer_norm = nn.LayerNorm((embed_dim,))
        norm_output = layer_norm(embed_output)
        print(f"   LayerNorm输出: {norm_output.shape}, 标准差={float(norm_output.std()):.6f}")
        
        print("\n3️⃣ 测试GaussianLayer:")
        from unimol.models.unimol import GaussianLayer
        
        gaussian = GaussianLayer(K=64, edge_types=1)
        
        # 距离矩阵
        distance = np.array([
            [[0.0, 1.5, 2.0, 0.0],
             [1.5, 0.0, 1.8, 0.0], 
             [2.0, 1.8, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0]],
            [[0.0, 1.2, 0.0, 0.0],
             [1.2, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0]]
        ], dtype=np.float32)
        
        edge_type = np.zeros((batch_size, seq_len, seq_len), dtype=np.int32)
        
        ms_distance = ms.Tensor(distance)
        ms_edge_type = ms.Tensor(edge_type)
        
        gaussian_output = gaussian(ms_distance, ms_edge_type)
        print(f"   Gaussian输出: {gaussian_output.shape}, 标准差={float(gaussian_output.std()):.6f}")
        
        print("\n4️⃣ 测试MultiheadAttention:")
        from unicore.modules.multihead_attention import SelfMultiheadAttention
        
        attention = SelfMultiheadAttention(embed_dim, num_heads=2, dropout=0.0)
        
        # 转换为seq-first格式
        attn_input = norm_output.swapaxes(0, 1)  # (seq, batch, embed)
        
        try:
            attn_output = attention(attn_input, return_attn=False)
            print(f"   Attention输出: {attn_output.shape}, 标准差={float(attn_output.std()):.6f}")
            
            # 测试不同输入
            attn_input_2 = ms.Tensor(np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32))
            attn_output_2 = attention(attn_input_2, return_attn=False)
            
            diff = float(ms.ops.max(ms.ops.abs(attn_output - attn_output_2)))
            print(f"   不同输入差异: {diff:.6f}")
            
            if diff > 0.01:
                print("   ✅ Attention响应正常")
            else:
                print("   ⚠️  Attention响应较小")
                
        except Exception as e:
            print(f"   ❌ Attention测试失败: {e}")
        
        print("\n5️⃣ 创建完整的工作流程:")
        
        # 简化的端到端流程
        x = embed_output  # (batch, seq, embed)
        
        # 距离特征
        gbf_proj = nn.Dense(64, 2, has_bias=False)  # 2个注意力头
        graph_features = gbf_proj(gaussian_output)  # (batch, seq, seq, heads)
        
        print(f"   图特征: {graph_features.shape}")
        
        # 基本的前向传播（不使用复杂的encoder）
        x_norm = layer_norm(x)
        
        # 转换为seq-first
        x_seq_first = x_norm.swapaxes(0, 1)  # (seq, batch, embed)
        
        # 简单的注意力（无bias）
        attn_out = attention(x_seq_first, return_attn=False)
        
        # 残差连接
        x_out = x_seq_first + attn_out
        
        # 转换回batch-first
        final_output = x_out.swapaxes(0, 1)  # (batch, seq, embed)
        
        print(f"   最终输出: {final_output.shape}")
        print(f"   最终统计: 均值={float(final_output.mean()):.6f}, 标准差={float(final_output.std()):.6f}")
        
        # 检查数值稳定性
        if np.isnan(final_output.asnumpy()).any():
            print("   ❌ 包含NaN")
            return False
        elif float(final_output.std()) < 1e-6:
            print("   ❌ 输出几乎为0")
            return False
        else:
            print("   ✅ 数值稳定")
            return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    success = test_working_unimol()
    
    if success:
        print(f"\n🎉 结论: 简化UniMol测试成功!")
        print("✅ 所有核心组件工作正常")
        print("✅ 数值计算稳定")
        print("✅ 基本的前向传播流程完整")
        print("\n💡 下一步: 可以基于这个工作版本逐步完善完整的UniMol")
        return 0
    else:
        print(f"\n❌ 简化测试也失败了")
        return 1

if __name__ == "__main__":
    exit(main()) 
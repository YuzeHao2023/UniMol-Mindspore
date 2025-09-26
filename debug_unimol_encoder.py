#!/usr/bin/env python3
"""
专门调试UniMol encoder部分
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def debug_encoder():
    """调试encoder部分"""
    print("🔍 调试UniMol Encoder")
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
    batch_size = 2
    seq_len = 4
    embed_dim = 32
    
    # 创建测试输入
    x = ms.Tensor(np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32))
    
    # 创建padding mask
    src_tokens = np.array([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=np.int32)
    padding_mask = ms.Tensor(src_tokens == 0)
    
    # 创建attention bias
    attn_bias = ms.Tensor(np.random.randn(batch_size * 2, seq_len, seq_len).astype(np.float32))
    
    print(f"输入形状: {x.shape}")
    print(f"输入统计: 均值={float(x.mean()):.6f}, 标准差={float(x.std()):.6f}")
    print(f"padding_mask: {padding_mask}")
    print(f"attn_bias形状: {attn_bias.shape}")
    
    try:
        # 导入encoder
        from unimol.models.transformer_encoder_with_pair import TransformerEncoderWithPair
        
        # 创建encoder
        encoder = TransformerEncoderWithPair(
            encoder_layers=1,
            embed_dim=embed_dim,
            ffn_embed_dim=64,
            attention_heads=2,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            max_seq_len=512,
            activation_fn='gelu',
            post_ln=False,
        )
        
        print("\n🚀 执行encoder...")
        result = encoder(x, padding_mask=padding_mask, attn_mask=attn_bias)
        
        if isinstance(result, tuple) and len(result) == 5:
            encoder_rep, encoder_pair_rep, delta_pair_rep, x_norm, delta_norm = result
            
            print(f"\n📊 Encoder结果:")
            print(f"   encoder_rep形状: {encoder_rep.shape}")
            print(f"   encoder_rep统计: 均值={float(encoder_rep.mean()):.6f}, 标准差={float(encoder_rep.std()):.6f}")
            
            print(f"   encoder_pair_rep形状: {encoder_pair_rep.shape}")
            print(f"   encoder_pair_rep统计: 均值={float(encoder_pair_rep.mean()):.6f}, 标准差={float(encoder_pair_rep.std()):.6f}")
            
            print(f"   x_norm: {float(x_norm):.6f}")
            print(f"   delta_norm: {float(delta_norm):.6f}")
            
            # 检查是否有零输出
            if float(encoder_rep.std()) < 1e-6:
                print("   ❌ encoder_rep输出为零！")
                
                # 检查非padding位置
                non_padding_mask = ~padding_mask
                if ms.ops.any(non_padding_mask):
                    # 转换为seq-first格式的mask
                    non_padding_seq_first = non_padding_mask.swapaxes(0, 1)  # (seq, batch)
                    
                    # 获取非padding位置的值
                    encoder_np = encoder_rep.asnumpy()
                    non_padding_np = non_padding_seq_first.asnumpy()
                    
                    non_padding_values = encoder_np[non_padding_np]
                    if len(non_padding_values) > 0:
                        print(f"   非padding位置统计: 均值={np.mean(non_padding_values):.6f}, 标准差={np.std(non_padding_values):.6f}")
                    else:
                        print("   没有非padding位置")
                else:
                    print("   所有位置都是padding")
            else:
                print("   ✅ encoder_rep输出正常")
                
        else:
            print(f"   ❌ encoder返回值数量错误: {len(result) if isinstance(result, tuple) else 'not tuple'}")
            
    except Exception as e:
        print(f"   ❌ encoder测试失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    debug_encoder()

if __name__ == "__main__":
    main() 
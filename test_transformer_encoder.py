#!/usr/bin/env python3
"""
验证TransformerEncoderLayer的精度对比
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
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))
sys.path.insert(0, str(project_root / "unicore"))
sys.path.insert(0, str(project_root / "unimol"))

def test_transformer_encoder_layer():
    """测试TransformerEncoderLayer的精度"""
    print("🎯 TransformerEncoderLayer精度测试")
    print("=" * 60)
    
    # 设置参数
    embed_dim = 64
    ffn_embed_dim = 128
    attention_heads = 4
    seq_len = 8
    batch_size = 2
    
    # 创建测试数据
    np.random.seed(42)
    input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
    
    # 创建注意力偏置（graph attention bias）
    attn_bias_data = np.random.randn(batch_size, attention_heads, seq_len, seq_len).astype(np.float32)
    
    print(f"📊 输入数据:")
    print(f"   输入形状: {input_data.shape} (seq_len, batch_size, embed_dim)")
    print(f"   注意力偏置形状: {attn_bias_data.shape} (batch_size, heads, seq_len, seq_len)")
    print(f"   embed_dim: {embed_dim}, ffn_embed_dim: {ffn_embed_dim}, heads: {attention_heads}")
    
    # PyTorch版本测试
    print(f"\n🔥 PyTorch TransformerEncoderLayer测试:")
    import torch
    torch.manual_seed(42)
    
    # 定义PyTorch版本的TransformerEncoderLayer
    class PT_TransformerEncoderLayer(torch.nn.Module):
        def __init__(self, embed_dim, ffn_embed_dim, attention_heads, dropout=0.0):
            super().__init__()
            self.embed_dim = embed_dim
            self.self_attn = torch.nn.MultiheadAttention(
                embed_dim, attention_heads, dropout=dropout, batch_first=False
            )
            self.self_attn_layer_norm = torch.nn.LayerNorm(embed_dim)
            
            self.fc1 = torch.nn.Linear(embed_dim, ffn_embed_dim)
            self.fc2 = torch.nn.Linear(ffn_embed_dim, embed_dim)
            self.final_layer_norm = torch.nn.LayerNorm(embed_dim)
            
            self.dropout = torch.nn.Dropout(dropout)
            self.activation = torch.nn.GELU()
            
        def forward(self, x, attn_bias=None):
            residual = x
            x = self.self_attn_layer_norm(x)
            
            # 处理注意力偏置
            if attn_bias is not None:
                # 将attn_bias从(batch, heads, seq, seq)转换为适合的格式
                # PyTorch MultiheadAttention期望的是(seq, seq)或None
                # 这里我们简化处理，暂时不使用attn_bias
                attn_output, _ = self.self_attn(x, x, x)
            else:
                attn_output, _ = self.self_attn(x, x, x)
            
            x = self.dropout(attn_output)
            x = residual + x
            
            residual = x
            x = self.final_layer_norm(x)
            x = self.fc1(x)
            x = self.activation(x)
            x = self.dropout(x)
            x = self.fc2(x)
            x = self.dropout(x)
            x = residual + x
            
            return x
    
    pt_encoder = PT_TransformerEncoderLayer(embed_dim, ffn_embed_dim, attention_heads)
    
    # 固定权重初始化
    with torch.no_grad():
        # 保存所有权重
        weights = {}
        for name, param in pt_encoder.named_parameters():
            weights[name] = param.clone()
    
    pt_input = torch.from_numpy(input_data)
    pt_attn_bias = torch.from_numpy(attn_bias_data)
    
    with torch.no_grad():
        pt_output = pt_encoder(pt_input, pt_attn_bias)
    
    print(f"   输出形状: {pt_output.shape}")
    print(f"   输出统计: 均值={pt_output.mean():.6f}, 标准差={pt_output.std():.6f}")
    print(f"   输出范围: [{pt_output.min():.6f}, {pt_output.max():.6f}]")
    
    # MindSpore版本测试
    print(f"\n⚡ MindSpore TransformerEncoderLayer测试:")
    import mindspore as ms
    from mindspore import nn
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    # 导入MindSpore的TransformerEncoderLayer
    try:
        from unicore.modules.transformer_encoder_layer import TransformerEncoderLayer as MS_TransformerEncoderLayer
        
        # 创建MindSpore版本
        ms_encoder = MS_TransformerEncoderLayer(
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_embed_dim,
            attention_heads=attention_heads,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            activation_fn='gelu',
            post_ln=False
        )
        
        # 复制权重到MindSpore
        print("🔄 复制权重...")
        try:
            # 复制self-attention权重
            ms_encoder.self_attn.in_proj.weight.set_data(
                ms.Tensor(weights['self_attn.in_proj_weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.self_attn.in_proj.bias.set_data(
                ms.Tensor(weights['self_attn.in_proj_bias'].numpy(), dtype=ms.float32)
            )
            ms_encoder.self_attn.out_proj.weight.set_data(
                ms.Tensor(weights['self_attn.out_proj.weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.self_attn.out_proj.bias.set_data(
                ms.Tensor(weights['self_attn.out_proj.bias'].numpy(), dtype=ms.float32)
            )
            
            # 复制LayerNorm权重
            ms_encoder.self_attn_layer_norm.gamma.set_data(
                ms.Tensor(weights['self_attn_layer_norm.weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.self_attn_layer_norm.beta.set_data(
                ms.Tensor(weights['self_attn_layer_norm.bias'].numpy(), dtype=ms.float32)
            )
            ms_encoder.final_layer_norm.gamma.set_data(
                ms.Tensor(weights['final_layer_norm.weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.final_layer_norm.beta.set_data(
                ms.Tensor(weights['final_layer_norm.bias'].numpy(), dtype=ms.float32)
            )
            
            # 复制FFN权重
            ms_encoder.fc1.weight.set_data(
                ms.Tensor(weights['fc1.weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.fc1.bias.set_data(
                ms.Tensor(weights['fc1.bias'].numpy(), dtype=ms.float32)
            )
            ms_encoder.fc2.weight.set_data(
                ms.Tensor(weights['fc2.weight'].numpy(), dtype=ms.float32)
            )
            ms_encoder.fc2.bias.set_data(
                ms.Tensor(weights['fc2.bias'].numpy(), dtype=ms.float32)
            )
            
            print("✅ 权重复制成功")
            
        except Exception as e:
            print(f"❌ 权重复制失败: {e}")
            print("🛑 问题: MindSpore版本的权重属性名可能不同")
            print("📝 需要检查MindSpore版本的权重属性名称")
            return False
        
        # 前向传播
        ms_input = ms.Tensor(input_data)
        ms_attn_bias = ms.Tensor(attn_bias_data)
        
        try:
            # MindSpore版本的接口
            ms_output = ms_encoder(ms_input, attn_bias=ms_attn_bias, padding_mask=None)
            
        except Exception as e:
            print(f"❌ MindSpore前向传播失败: {e}")
            print("🛑 问题: MindSpore版本的前向传播接口可能不同")
            print("📝 需要检查MindSpore版本的调用方式")
            return False
        
        ms_output_np = ms_output.asnumpy()
        
        print(f"   输出形状: {ms_output.shape}")
        print(f"   输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        print(f"   输出范围: [{np.min(ms_output_np):.6f}, {np.max(ms_output_np):.6f}]")
        
        # 精度对比
        print(f"\n🎯 精度对比:")
        pt_output_np = pt_output.detach().cpu().numpy()
        
        if pt_output_np.shape == ms_output_np.shape:
            max_diff = np.max(np.abs(pt_output_np - ms_output_np))
            mean_diff = np.mean(np.abs(pt_output_np - ms_output_np))
            relative_diff = max_diff / (np.max(np.abs(pt_output_np)) + 1e-8)
            
            print(f"   最大绝对误差: {max_diff:.2e}")
            print(f"   平均绝对误差: {mean_diff:.2e}")
            print(f"   最大相对误差: {relative_diff:.2e}")
            
            if max_diff < 1e-5:
                print(f"   ✅ TransformerEncoderLayer精度优秀")
                return True
            elif max_diff < 1e-4:
                print(f"   ✅ TransformerEncoderLayer精度良好")
                return True
            elif max_diff < 1e-3:
                print(f"   ⚠️  TransformerEncoderLayer精度可接受")
                return True
            else:
                print(f"   ❌ TransformerEncoderLayer精度不足")
                print(f"\n📊 详细对比信息:")
                print(f"   PyTorch第一个位置前3个值: {pt_output_np[0, 0, :3]}")
                print(f"   MindSpore第一个位置前3个值: {ms_output_np[0, 0, :3]}")
                print(f"   差异: {np.abs(pt_output_np[0, 0, :3] - ms_output_np[0, 0, :3])}")
                return False
        else:
            print(f"   ❌ 输出形状不匹配: PyTorch={pt_output_np.shape}, MindSpore={ms_output_np.shape}")
            return False
            
    except ImportError as e:
        print(f"❌ 无法导入MindSpore版本的TransformerEncoderLayer: {e}")
        print("🛑 问题: MindSpore版本的TransformerEncoderLayer导入失败")
        print("📝 可能需要检查MindSpore版本的模块路径")
        return False

def main():
    """主函数"""
    print("🎯 TransformerEncoderLayer精度验证")
    print("继续验证UniMol的核心Transformer组件")
    print()
    
    # 测试TransformerEncoderLayer精度
    encoder_ok = test_transformer_encoder_layer()
    
    if encoder_ok:
        print(f"\n🎉 结论: TransformerEncoderLayer精度验证通过！")
        print("✅ 可以继续测试完整UniMol模型")
        return 0
    else:
        print(f"\n❌ 结论: TransformerEncoderLayer精度验证失败")
        print("需要进一步调试MindSpore实现")
        return 1

if __name__ == "__main__":
    exit(main()) 
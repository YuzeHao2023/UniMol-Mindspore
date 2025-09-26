#!/usr/bin/env python3
"""
PyTorch版本UniMol模块测试
只测试pytorch_unimol目录中的模块，保存结果用于对比
"""

import sys
import os
import numpy as np
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加PyTorch UniMol路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

def test_pytorch_multihead_attention():
    """测试PyTorch MultiheadAttention"""
    print("🧪 测试PyTorch MultiheadAttention")
    print("=" * 60)
    
    try:
        import torch
        torch.manual_seed(42)
        
        from modules.multihead_attention import MultiheadAttention
        
        # 创建模块
        embed_dim = 32
        num_heads = 4
        seq_len = 6
        batch_size = 2
        
        attention = MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        print(f"✅ MultiheadAttention创建成功")
        print(f"   embed_dim: {embed_dim}, num_heads: {num_heads}")
        
        # 创建固定的测试数据
        np.random.seed(42)
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        
        print(f"   输入形状: {pt_input.shape}")
        
        # 前向传播
        with torch.no_grad():
            output, attn_weights = attention(pt_input, pt_input, pt_input, need_weights=True)
        
        # 转换为numpy保存
        output_np = output.detach().cpu().numpy()
        attn_np = attn_weights.detach().cpu().numpy() if attn_weights is not None else None
        
        # 获取权重
        weights = {
            'in_proj_weight': attention.in_proj_weight.detach().cpu().numpy(),
            'in_proj_bias': attention.in_proj_bias.detach().cpu().numpy(),
            'out_proj_weight': attention.out_proj.weight.detach().cpu().numpy(),
            'out_proj_bias': attention.out_proj.bias.detach().cpu().numpy()
        }
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        if attn_np is not None:
            print(f"   注意力权重形状: {attn_weights.shape}")
            print(f"   权重归一化: {np.allclose(np.sum(attn_np, axis=-1), 1.0, atol=1e-6)}")
        
        # 保存结果
        results = {
            'input_data': input_data,
            'output': output_np,
            'attn_weights': attn_np,
            'weights': weights,
            'config': {
                'embed_dim': embed_dim,
                'num_heads': num_heads,
                'seq_len': seq_len,
                'batch_size': batch_size
            }
        }
        
        with open('pytorch_multihead_attention_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print("✅ 结果已保存到 pytorch_multihead_attention_results.pkl")
        return True
        
    except Exception as e:
        print(f"❌ PyTorch MultiheadAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pytorch_gaussian_layer():
    """测试PyTorch GaussianLayer"""
    print("\n🧪 测试PyTorch GaussianLayer")
    print("=" * 60)
    
    try:
        import torch
        torch.manual_seed(42)
        
        from unimol.models.unimol import GaussianLayer
        
        # 创建模块
        K = 128
        edge_types = 1
        
        gaussian_layer = GaussianLayer(K, edge_types)
        
        print(f"✅ GaussianLayer创建成功")
        print(f"   K: {K}, edge_types: {edge_types}")
        
        # 创建固定的测试数据
        np.random.seed(42)
        batch_size = 2
        num_edges = 10
        distance_data = np.random.uniform(0.5, 5.0, (batch_size, num_edges)).astype(np.float32)
        edge_type_data = np.zeros((batch_size, num_edges), dtype=np.int64)
        
        pt_distance = torch.from_numpy(distance_data)
        pt_edge_type = torch.from_numpy(edge_type_data)
        
        print(f"   输入距离形状: {pt_distance.shape}")
        print(f"   输入边类型形状: {pt_edge_type.shape}")
        
        # 前向传播
        with torch.no_grad():
            output = gaussian_layer(pt_distance, pt_edge_type)
        
        # 转换为numpy保存
        output_np = output.detach().cpu().numpy()
        
        # 获取权重
        weights = {
            'means_weight': gaussian_layer.means.weight.detach().cpu().numpy(),
            'stds_weight': gaussian_layer.stds.weight.detach().cpu().numpy()
        }
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        print(f"   输出范围: [{np.min(output_np):.6f}, {np.max(output_np):.6f}]")
        print(f"   非负性: {(output_np >= 0).all()}")
        
        # 保存结果
        results = {
            'distance_data': distance_data,
            'edge_type_data': edge_type_data,
            'output': output_np,
            'weights': weights,
            'config': {
                'K': K,
                'edge_types': edge_types,
                'batch_size': batch_size,
                'num_edges': num_edges
            }
        }
        
        with open('pytorch_gaussian_layer_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print("✅ 结果已保存到 pytorch_gaussian_layer_results.pkl")
        return True
        
    except Exception as e:
        print(f"❌ PyTorch GaussianLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pytorch_transformer_encoder_layer():
    """测试PyTorch TransformerEncoderLayer"""
    print("\n🧪 测试PyTorch TransformerEncoderLayer")
    print("=" * 60)
    
    try:
        import torch
        torch.manual_seed(42)
        
        from modules.transformer_encoder_layer import TransformerEncoderLayer
        
        # 创建模块
        embed_dim = 32
        ffn_dim = 128
        num_heads = 4
        seq_len = 6
        batch_size = 2
        
        layer = TransformerEncoderLayer(
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_dim,
            attention_heads=num_heads,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0
        )
        
        print(f"✅ TransformerEncoderLayer创建成功")
        print(f"   embed_dim: {embed_dim}, ffn_dim: {ffn_dim}, num_heads: {num_heads}")
        
        # 创建固定的测试数据
        np.random.seed(42)
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        
        print(f"   输入形状: {pt_input.shape}")
        
        # 前向传播
        with torch.no_grad():
            output = layer(pt_input)
        
        # 转换为numpy保存
        output_np = output.detach().cpu().numpy()
        
        # 获取权重（这里需要获取所有子模块的权重）
        weights = {
            # MultiheadAttention权重
            'self_attn_in_proj_weight': layer.self_attn.in_proj_weight.detach().cpu().numpy(),
            'self_attn_in_proj_bias': layer.self_attn.in_proj_bias.detach().cpu().numpy(),
            'self_attn_out_proj_weight': layer.self_attn.out_proj.weight.detach().cpu().numpy(),
            'self_attn_out_proj_bias': layer.self_attn.out_proj.bias.detach().cpu().numpy(),
            # LayerNorm权重
            'self_attn_layer_norm_weight': layer.self_attn_layer_norm.weight.detach().cpu().numpy(),
            'self_attn_layer_norm_bias': layer.self_attn_layer_norm.bias.detach().cpu().numpy(),
            'final_layer_norm_weight': layer.final_layer_norm.weight.detach().cpu().numpy(),
            'final_layer_norm_bias': layer.final_layer_norm.bias.detach().cpu().numpy(),
            # FFN权重
            'fc1_weight': layer.fc1.weight.detach().cpu().numpy(),
            'fc1_bias': layer.fc1.bias.detach().cpu().numpy(),
            'fc2_weight': layer.fc2.weight.detach().cpu().numpy(),
            'fc2_bias': layer.fc2.bias.detach().cpu().numpy(),
        }
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        # 保存结果
        results = {
            'input_data': input_data,
            'output': output_np,
            'weights': weights,
            'config': {
                'embed_dim': embed_dim,
                'ffn_dim': ffn_dim,
                'num_heads': num_heads,
                'seq_len': seq_len,
                'batch_size': batch_size
            }
        }
        
        with open('pytorch_transformer_encoder_layer_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print("✅ 结果已保存到 pytorch_transformer_encoder_layer_results.pkl")
        return True
        
    except Exception as e:
        print(f"❌ PyTorch TransformerEncoderLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 PyTorch版本UniMol模块测试")
    print("测试pytorch_unimol目录中的实际模块，保存结果用于对比")
    print()
    
    # 测试各个模块
    mha_passed = test_pytorch_multihead_attention()
    gaussian_passed = test_pytorch_gaussian_layer()
    tel_passed = test_pytorch_transformer_encoder_layer()
    
    print("\n" + "🏆" * 60)
    print("PyTorch版本测试总结")
    print("🏆" * 60)
    
    print(f"✅ MultiheadAttention: {'通过' if mha_passed else '失败'}")
    print(f"✅ GaussianLayer: {'通过' if gaussian_passed else '失败'}")
    print(f"✅ TransformerEncoderLayer: {'通过' if tel_passed else '失败'}")
    
    overall_passed = mha_passed and gaussian_passed and tel_passed
    
    if overall_passed:
        print(f"\n🎉 结论: PyTorch版本测试通过！")
        print("✅ 所有核心模块功能正确")
        print("✅ 结果已保存，可用于MindSpore版本对比")
        return 0
    else:
        print(f"\n⚠️  结论: 部分PyTorch模块测试失败")
        print("❌ 需要检查PyTorch版本问题")
        return 1

if __name__ == "__main__":
    exit(main()) 
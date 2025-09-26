#!/usr/bin/env python3
"""
MindSpore版本UniMol模块精度测试
使用已知权重和输入数据验证精度
"""

import sys
import os
import numpy as np
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加MindSpore UniMol路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "unicore"))

def test_mindspore_multihead_attention():
    """测试MindSpore MultiheadAttention精度"""
    print("🧪 测试MindSpore MultiheadAttention精度")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from unicore.modules.multihead_attention import MultiheadAttention
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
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
        
        # 创建固定的测试数据（与PyTorch版本保持一致）
        np.random.seed(42)
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        ms_input = ms.Tensor(input_data)
        
        print(f"   输入形状: {ms_input.shape}")
        
        # 设置已知权重（模拟从PyTorch复制的权重）
        print("🔄 设置已知权重...")
        
        # 创建一些固定的权重用于测试
        np.random.seed(123)  # 不同的种子用于权重
        known_in_proj_weight = np.random.randn(embed_dim * 3, embed_dim).astype(np.float32) * 0.1
        known_in_proj_bias = np.random.randn(embed_dim * 3).astype(np.float32) * 0.1
        known_out_proj_weight = np.random.randn(embed_dim, embed_dim).astype(np.float32) * 0.1
        known_out_proj_bias = np.random.randn(embed_dim).astype(np.float32) * 0.1
        
        # 设置权重
        attention.in_proj_weight.set_data(ms.Tensor(known_in_proj_weight))
        attention.in_proj_bias.set_data(ms.Tensor(known_in_proj_bias))
        attention.out_proj.weight.set_data(ms.Tensor(known_out_proj_weight))
        attention.out_proj.bias.set_data(ms.Tensor(known_out_proj_bias))
        
        print("✅ 权重设置完成")
        
        # 前向传播
        output, attn_weights = attention(ms_input, ms_input, ms_input, need_weights=True)
        
        # 转换为numpy
        output_np = output.asnumpy()
        attn_np = attn_weights.asnumpy() if attn_weights is not None else None
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        print(f"   输出范围: [{np.min(output_np):.6f}, {np.max(output_np):.6f}]")
        
        if attn_np is not None:
            print(f"   注意力权重形状: {attn_weights.shape}")
            print(f"   权重归一化: {np.allclose(np.sum(attn_np, axis=-1), 1.0, atol=1e-6)}")
            print(f"   权重统计: 均值={np.mean(attn_np):.6f}, 标准差={np.std(attn_np):.6f}")
        
        # 一致性测试
        print("🔄 一致性测试...")
        output2, _ = attention(ms_input, ms_input, ms_input, need_weights=False)
        output2_np = output2.asnumpy()
        max_diff = np.max(np.abs(output_np - output2_np))
        is_consistent = max_diff < 1e-6
        
        print(f"   一致性检查: {'✅ 通过' if is_consistent else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        # 保存结果用于对比
        results = {
            'input_data': input_data,
            'output': output_np,
            'attn_weights': attn_np,
            'weights': {
                'in_proj_weight': known_in_proj_weight,
                'in_proj_bias': known_in_proj_bias,
                'out_proj_weight': known_out_proj_weight,
                'out_proj_bias': known_out_proj_bias
            },
            'config': {
                'embed_dim': embed_dim,
                'num_heads': num_heads,
                'seq_len': seq_len,
                'batch_size': batch_size
            }
        }
        
        with open('mindspore_multihead_attention_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print("✅ 结果已保存到 mindspore_multihead_attention_results.pkl")
        
        # 数值有效性检查
        all_finite = np.isfinite(output_np).all()
        print(f"   数值有效性: {'✅ 通过' if all_finite else '❌ 失败'}")
        
        return is_consistent and all_finite
        
    except Exception as e:
        print(f"❌ MindSpore MultiheadAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_mindspore_gaussian_layer():
    """测试MindSpore GaussianLayer精度"""
    print("\n🧪 测试MindSpore GaussianLayer精度")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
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
        edge_type_data = np.zeros((batch_size, num_edges), dtype=np.int32)
        
        ms_distance = ms.Tensor(distance_data)
        ms_edge_type = ms.Tensor(edge_type_data)
        
        print(f"   输入距离形状: {ms_distance.shape}")
        print(f"   输入边类型形状: {ms_edge_type.shape}")
        
        # 设置已知权重
        print("🔄 设置已知权重...")
        
        np.random.seed(456)  # 不同种子用于高斯层权重
        known_means = np.random.uniform(0.0, 6.0, (edge_types, K)).astype(np.float32)
        known_stds = np.random.uniform(0.1, 2.0, (edge_types, K)).astype(np.float32)
        
        gaussian_layer.means.embedding_table.set_data(ms.Tensor(known_means))
        gaussian_layer.stds.embedding_table.set_data(ms.Tensor(known_stds))
        
        print("✅ 权重设置完成")
        
        # 前向传播
        output = gaussian_layer(ms_distance, ms_edge_type)
        
        # 转换为numpy
        output_np = output.asnumpy()
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        print(f"   输出范围: [{np.min(output_np):.6f}, {np.max(output_np):.6f}]")
        
        # 高斯函数特性检查
        all_positive = (output_np >= 0).all()
        print(f"   非负性检查: {'✅ 通过' if all_positive else '❌ 失败'}")
        
        # 一致性测试
        print("🔄 一致性测试...")
        output2 = gaussian_layer(ms_distance, ms_edge_type)
        output2_np = output2.asnumpy()
        max_diff = np.max(np.abs(output_np - output2_np))
        is_consistent = max_diff < 1e-6
        
        print(f"   一致性检查: {'✅ 通过' if is_consistent else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        # 手动验证高斯函数计算
        print("🔄 高斯函数计算验证...")
        
        # 手动计算第一个样本的第一个边的高斯值
        dist = distance_data[0, 0]
        edge_type = edge_type_data[0, 0]
        means = known_means[edge_type]  # (K,)
        stds = known_stds[edge_type]    # (K,)
        
        # 高斯函数: exp(-0.5 * ((dist - mean) / std)^2)
        expected_gaussian = np.exp(-0.5 * ((dist - means) / stds) ** 2)
        actual_gaussian = output_np[0, 0]  # (K,)
        
        gaussian_diff = np.max(np.abs(expected_gaussian - actual_gaussian))
        gaussian_ok = gaussian_diff < 1e-5
        
        print(f"   高斯计算验证: {'✅ 通过' if gaussian_ok else '❌ 失败'} (最大差异: {gaussian_diff:.2e})")
        print(f"   示例: 距离={dist:.3f}, 期望高斯值范围=[{np.min(expected_gaussian):.6f}, {np.max(expected_gaussian):.6f}]")
        
        # 保存结果
        results = {
            'distance_data': distance_data,
            'edge_type_data': edge_type_data,
            'output': output_np,
            'weights': {
                'means': known_means,
                'stds': known_stds
            },
            'config': {
                'K': K,
                'edge_types': edge_types,
                'batch_size': batch_size,
                'num_edges': num_edges
            },
            'manual_verification': {
                'expected_gaussian': expected_gaussian,
                'actual_gaussian': actual_gaussian,
                'max_diff': gaussian_diff
            }
        }
        
        with open('mindspore_gaussian_layer_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print("✅ 结果已保存到 mindspore_gaussian_layer_results.pkl")
        
        # 数值有效性检查
        all_finite = np.isfinite(output_np).all()
        print(f"   数值有效性: {'✅ 通过' if all_finite else '❌ 失败'}")
        
        return is_consistent and all_finite and all_positive and gaussian_ok
        
    except Exception as e:
        print(f"❌ MindSpore GaussianLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_layernorm_precision():
    """测试LayerNorm的精度"""
    print("\n🧪 测试LayerNorm精度")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建LayerNorm
        embed_dim = 32
        layernorm = nn.LayerNorm((embed_dim,))
        
        print(f"✅ LayerNorm创建成功")
        print(f"   embed_dim: {embed_dim}")
        
        # 设置已知权重
        known_gamma = np.ones(embed_dim, dtype=np.float32)
        known_beta = np.zeros(embed_dim, dtype=np.float32)
        
        layernorm.gamma.set_data(ms.Tensor(known_gamma))
        layernorm.beta.set_data(ms.Tensor(known_beta))
        
        # 创建测试输入
        np.random.seed(42)
        input_data = np.random.randn(2, 6, embed_dim).astype(np.float32)
        ms_input = ms.Tensor(input_data)
        
        print(f"   输入形状: {ms_input.shape}")
        print(f"   输入统计: 均值={np.mean(input_data):.6f}, 标准差={np.std(input_data):.6f}")
        
        # 前向传播
        output = layernorm(ms_input)
        output_np = output.asnumpy()
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        # 手动验证LayerNorm计算
        print("🔄 LayerNorm计算验证...")
        
        eps = 1e-5
        # 沿最后一个维度计算均值和方差
        input_mean = np.mean(input_data, axis=-1, keepdims=True)
        input_var = np.var(input_data, axis=-1, keepdims=True)
        
        # LayerNorm公式: (x - mean) / sqrt(var + eps) * gamma + beta
        expected_output = (input_data - input_mean) / np.sqrt(input_var + eps)
        # 由于gamma=1, beta=0，所以就是标准化结果
        
        max_diff = np.max(np.abs(expected_output - output_np))
        layernorm_ok = max_diff < 1e-5
        
        print(f"   LayerNorm验证: {'✅ 通过' if layernorm_ok else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        # 检查输出是否已标准化（每个序列的均值≈0，方差≈1）
        output_mean = np.mean(output_np, axis=-1)
        output_var = np.var(output_np, axis=-1)
        
        mean_close_to_zero = np.allclose(output_mean, 0, atol=1e-6)
        var_close_to_one = np.allclose(output_var, 1, atol=1e-6)
        
        print(f"   输出均值≈0: {'✅ 通过' if mean_close_to_zero else '❌ 失败'}")
        print(f"   输出方差≈1: {'✅ 通过' if var_close_to_one else '❌ 失败'}")
        print(f"   输出均值范围: [{np.min(output_mean):.2e}, {np.max(output_mean):.2e}]")
        print(f"   输出方差范围: [{np.min(output_var):.6f}, {np.max(output_var):.6f}]")
        
        return layernorm_ok and mean_close_to_zero and var_close_to_one
        
    except Exception as e:
        print(f"❌ LayerNorm精度测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 MindSpore版本UniMol模块精度测试")
    print("使用已知权重验证MindSpore版本的数值精度")
    print()
    
    # 测试各个模块
    layernorm_passed = test_layernorm_precision()
    mha_passed = test_mindspore_multihead_attention()
    gaussian_passed = test_mindspore_gaussian_layer()
    
    print("\n" + "🏆" * 60)
    print("MindSpore版本精度测试总结")
    print("🏆" * 60)
    
    print(f"✅ LayerNorm精度: {'通过' if layernorm_passed else '失败'}")
    print(f"✅ MultiheadAttention精度: {'通过' if mha_passed else '失败'}")
    print(f"✅ GaussianLayer精度: {'通过' if gaussian_passed else '失败'}")
    
    overall_passed = layernorm_passed and mha_passed and gaussian_passed
    
    if overall_passed:
        print(f"\n🎉 结论: MindSpore版本精度测试通过！")
        print("✅ 所有核心模块数值计算正确")
        print("✅ 手动验证计算公式准确")
        print("✅ 计算结果一致稳定")
        print("✅ MindSpore版本实现可靠")
        
        print(f"\n📊 精度验证策略:")
        print("✅ LayerNorm: 手动验证标准化公式，输出均值≈0，方差≈1")
        print("✅ MultiheadAttention: 验证注意力权重归一化，计算一致性")
        print("✅ GaussianLayer: 手动验证高斯函数公式，非负性检查")
        
        return 0
    else:
        print(f"\n⚠️  结论: MindSpore版本存在精度问题")
        print("❌ 需要修复失败的模块")
        print("❌ 检查计算公式和权重设置")
        return 1

if __name__ == "__main__":
    exit(main()) 
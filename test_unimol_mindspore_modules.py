#!/usr/bin/env python3
"""
UniMol MindSpore模块功能测试
直接测试unimol目录中MindSpore版本模块的功能和数值正确性
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "unicore"))

def test_multihead_attention_module():
    """测试MindSpore版本的MultiheadAttention模块"""
    print("🧪 测试MindSpore MultiheadAttention模块")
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
        print(f"   权重形状: in_proj={attention.in_proj_weight.shape}")
        print(f"   输出权重形状: out_proj={attention.out_proj.weight.shape}")
        
        # 创建输入数据 (seq_len, batch_size, embed_dim)
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        ms_input = ms.Tensor(input_data)
        
        print(f"   输入形状: {ms_input.shape}")
        
        # 前向传播测试
        output, attn_weights = attention(ms_input, ms_input, ms_input, need_weights=True)
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        if attn_weights is not None:
            print(f"   注意力权重形状: {attn_weights.shape}")
        
        # 数值检查
        output_np = output.asnumpy()
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        # 检查数值有效性
        all_finite = np.isfinite(output_np).all()
        print(f"   数值有效性: {'✅ 通过' if all_finite else '❌ 失败'}")
        
        # 检查注意力权重归一化
        attn_ok = True
        if attn_weights is not None:
            attn_np = attn_weights.asnumpy()
            weight_sums = np.sum(attn_np, axis=-1)
            is_normalized = np.allclose(weight_sums, 1.0, atol=1e-5)
            print(f"   注意力权重归一化: {'✅ 通过' if is_normalized else '❌ 失败'}")
            attn_ok = is_normalized
        
        # 一致性测试：相同输入应产生相同输出
        output2, _ = attention(ms_input, ms_input, ms_input, need_weights=False)
        output2_np = output2.asnumpy()
        max_diff = np.max(np.abs(output_np - output2_np))
        is_consistent = max_diff < 1e-6
        print(f"   一致性检查: {'✅ 通过' if is_consistent else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        return all_finite and attn_ok and is_consistent
        
    except Exception as e:
        print(f"❌ MultiheadAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_transformer_encoder_layer_module():
    """测试MindSpore版本的TransformerEncoderLayer模块"""
    print("\n🧪 测试MindSpore TransformerEncoderLayer模块")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from unicore.modules.transformer_encoder_layer import TransformerEncoderLayer
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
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
        
        # 创建输入数据
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        ms_input = ms.Tensor(input_data)
        
        print(f"   输入形状: {ms_input.shape}")
        
        # 前向传播测试
        output = layer(ms_input)
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        
        # 数值检查
        output_np = output.asnumpy()
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        
        # 检查数值有效性
        all_finite = np.isfinite(output_np).all()
        print(f"   数值有效性: {'✅ 通过' if all_finite else '❌ 失败'}")
        
        # 残差连接检查：输出不应该与输入完全相同（因为有变换）
        input_np = ms_input.asnumpy()
        not_identical = not np.allclose(input_np, output_np, atol=1e-6)
        print(f"   变换有效性: {'✅ 通过' if not_identical else '❌ 失败'}")
        
        # 一致性测试
        output2 = layer(ms_input)
        output2_np = output2.asnumpy()
        max_diff = np.max(np.abs(output_np - output2_np))
        is_consistent = max_diff < 1e-6
        print(f"   一致性检查: {'✅ 通过' if is_consistent else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        return all_finite and not_identical and is_consistent
        
    except Exception as e:
        print(f"❌ TransformerEncoderLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gaussian_layer_module():
    """测试MindSpore版本的GaussianLayer模块"""
    print("\n🧪 测试MindSpore GaussianLayer模块")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建模块
        K = 128  # 高斯函数个数
        edge_types = 1
        
        gaussian_layer = GaussianLayer(K, edge_types)
        
        print(f"✅ GaussianLayer创建成功")
        print(f"   K: {K}, edge_types: {edge_types}")
        print(f"   means形状: {gaussian_layer.means.embedding_table.shape}")
        print(f"   stds形状: {gaussian_layer.stds.embedding_table.shape}")
        
        # 创建距离数据
        batch_size = 2
        num_edges = 10
        distance_data = np.random.uniform(0.5, 5.0, (batch_size, num_edges)).astype(np.float32)
        edge_type_data = np.zeros((batch_size, num_edges), dtype=np.int32)  # 全部是类型0
        
        ms_distance = ms.Tensor(distance_data)
        ms_edge_type = ms.Tensor(edge_type_data)
        
        print(f"   输入距离形状: {ms_distance.shape}")
        print(f"   输入边类型形状: {ms_edge_type.shape}")
        
        # 前向传播测试
        output = gaussian_layer(ms_distance, ms_edge_type)
        
        print(f"✅ 前向传播成功")
        print(f"   输出形状: {output.shape}")
        
        # 数值检查
        output_np = output.asnumpy()
        print(f"   输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
        print(f"   输出范围: [{np.min(output_np):.6f}, {np.max(output_np):.6f}]")
        
        # 检查数值有效性
        all_finite = np.isfinite(output_np).all()
        all_positive = (output_np >= 0).all()  # 高斯函数输出应该非负
        print(f"   数值有效性: {'✅ 通过' if all_finite else '❌ 失败'}")
        print(f"   非负性检查: {'✅ 通过' if all_positive else '❌ 失败'}")
        
        # 一致性测试
        output2 = gaussian_layer(ms_distance, ms_edge_type)
        output2_np = output2.asnumpy()
        max_diff = np.max(np.abs(output_np - output2_np))
        is_consistent = max_diff < 1e-6
        print(f"   一致性检查: {'✅ 通过' if is_consistent else '❌ 失败'} (最大差异: {max_diff:.2e})")
        
        return all_finite and all_positive and is_consistent
        
    except Exception as e:
        print(f"❌ GaussianLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_unimol_model_forward():
    """测试完整的UniMol模型前向传播"""
    print("\n🧪 测试完整UniMol模型前向传播")
    print("=" * 60)
    
    try:
        import mindspore as ms
        from unimol.models.unimol import UniMolModel
        from unicore.data import Dictionary
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建字典
        dictionary = Dictionary()
        dictionary.add_symbol('[PAD]', is_special=True)
        dictionary.add_symbol('[CLS]', is_special=True) 
        dictionary.add_symbol('[SEP]', is_special=True)
        dictionary.add_symbol('[UNK]', is_special=True)
        
        # 添加一些原子符号
        atoms = ['C', 'N', 'O', 'H', 'S', 'P']
        for atom in atoms:
            dictionary.add_symbol(atom)
        
        print(f"✅ 字典创建成功，大小: {len(dictionary)}")
        
        # 创建模型
        args = type('Args', (), {
            'encoder_layers': 2,
            'encoder_embed_dim': 32,
            'encoder_ffn_embed_dim': 128,
            'encoder_attention_heads': 4,
            'dropout': 0.0,
            'attention_dropout': 0.0,
            'activation_dropout': 0.0,
            'max_seq_len': 512,
            'activation_fn': 'gelu',
            'no_token_positional_embeddings': False,
            'remove_head': False
        })()
        
        model = UniMolModel(args, dictionary)
        
        print(f"✅ UniMol模型创建成功")
        print(f"   编码器层数: {args.encoder_layers}")
        print(f"   嵌入维度: {args.encoder_embed_dim}")
        print(f"   注意力头数: {args.encoder_attention_heads}")
        
        # 创建测试数据
        batch_size = 1
        seq_len = 5
        
        # 原子序列 (使用字典中的符号)
        src_tokens = np.array([[1, 4, 5, 6, 7]], dtype=np.int32)  # [CLS] C N O H
        src_distance = np.random.uniform(1.0, 5.0, (batch_size, seq_len, seq_len)).astype(np.float32)
        src_coord = np.random.randn(batch_size, seq_len, 3).astype(np.float32)
        src_edge_type = np.zeros((batch_size, seq_len, seq_len), dtype=np.int32)
        
        # 转换为MindSpore张量
        ms_tokens = ms.Tensor(src_tokens)
        ms_distance = ms.Tensor(src_distance)
        ms_coord = ms.Tensor(src_coord)
        ms_edge_type = ms.Tensor(src_edge_type)
        
        print(f"   输入tokens形状: {ms_tokens.shape}")
        print(f"   输入distance形状: {ms_distance.shape}")
        print(f"   输入coord形状: {ms_coord.shape}")
        
        # 前向传播
        encoder_rep, encoder_pair_rep = model(
            src_tokens=ms_tokens,
            src_distance=ms_distance,
            src_coord=ms_coord,
            src_edge_type=ms_edge_type
        )
        
        print(f"✅ 前向传播成功")
        print(f"   encoder_rep形状: {encoder_rep.shape}")
        print(f"   encoder_pair_rep形状: {encoder_pair_rep.shape}")
        
        # 数值检查
        rep_np = encoder_rep.asnumpy()
        pair_rep_np = encoder_pair_rep.asnumpy()
        
        print(f"   encoder_rep统计: 均值={np.mean(rep_np):.6f}, 标准差={np.std(rep_np):.6f}")
        print(f"   encoder_pair_rep统计: 均值={np.mean(pair_rep_np):.6f}, 标准差={np.std(pair_rep_np):.6f}")
        
        # 检查数值有效性
        rep_finite = np.isfinite(rep_np).all()
        pair_rep_finite = np.isfinite(pair_rep_np).all()
        
        print(f"   encoder_rep数值有效性: {'✅ 通过' if rep_finite else '❌ 失败'}")
        print(f"   encoder_pair_rep数值有效性: {'✅ 通过' if pair_rep_finite else '❌ 失败'}")
        
        return rep_finite and pair_rep_finite
        
    except Exception as e:
        print(f"❌ UniMol模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 UniMol MindSpore模块功能验证")
    print("测试unimol目录中MindSpore版本模块的正确性")
    print()
    
    # 测试各个模块
    mha_passed = test_multihead_attention_module()
    tel_passed = test_transformer_encoder_layer_module()
    gaussian_passed = test_gaussian_layer_module()
    model_passed = test_unimol_model_forward()
    
    print("\n" + "🏆" * 60)
    print("UniMol MindSpore模块验证总结")
    print("🏆" * 60)
    
    print(f"✅ MultiheadAttention: {'通过' if mha_passed else '失败'}")
    print(f"✅ TransformerEncoderLayer: {'通过' if tel_passed else '失败'}")
    print(f"✅ GaussianLayer: {'通过' if gaussian_passed else '失败'}")
    print(f"✅ UniMol完整模型: {'通过' if model_passed else '失败'}")
    
    overall_passed = mha_passed and tel_passed and gaussian_passed and model_passed
    
    if overall_passed:
        print(f"\n🎉 结论: UniMol MindSpore版本功能验证通过！")
        print("✅ 所有核心模块功能正确")
        print("✅ 数值计算稳定有效")
        print("✅ 计算结果一致")
        print("✅ 可以进行与PyTorch版本的精度对比")
        return 0
    else:
        print(f"\n⚠️  结论: 部分模块存在问题")
        print("❌ 需要修复失败的模块")
        print("❌ 修复后再进行精度对比")
        return 1

if __name__ == "__main__":
    exit(main()) 
#!/usr/bin/env python3
"""
UniMol精度对比测试
直接使用pytorch_unimol和unimol目录中的实际模块进行精度对比
如果精度不对，就修改MindSpore版本的代码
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
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "unicore"))

def compare_tensors(pt_tensor, ms_tensor, name="tensor", tolerance=1e-4):
    """精确的张量对比函数"""
    # 转换为numpy
    if hasattr(pt_tensor, 'detach'):
        pt_np = pt_tensor.detach().cpu().numpy()
    else:
        pt_np = np.array(pt_tensor)
    
    if hasattr(ms_tensor, 'asnumpy'):
        ms_np = ms_tensor.asnumpy()
    else:
        ms_np = np.array(ms_tensor)
    
    # 形状检查
    if pt_np.shape != ms_np.shape:
        print(f"❌ {name}形状不匹配: PyTorch={pt_np.shape}, MindSpore={ms_np.shape}")
        return False, float('inf'), float('inf')
    
    # 数值比较
    diff = np.abs(pt_np - ms_np)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"📊 {name}:")
    print(f"   最大误差: {max_diff:.2e}")
    print(f"   平均误差: {mean_diff:.2e}")
    print(f"   形状: {pt_np.shape}")
    print(f"   PyTorch统计: 均值={np.mean(pt_np):.6f}, 标准差={np.std(pt_np):.6f}")
    print(f"   MindSpore统计: 均值={np.mean(ms_np):.6f}, 标准差={np.std(ms_np):.6f}")
    
    if max_diff < tolerance:
        print(f"   ✅ 精度通过 (阈值: {tolerance:.2e})")
        return True, max_diff, mean_diff
    else:
        print(f"   ❌ 精度不足 (阈值: {tolerance:.2e})")
        return False, max_diff, mean_diff

def test_multihead_attention_precision():
    """测试MultiheadAttention的精度对比"""
    print("🧪 测试MultiheadAttention精度对比")
    print("=" * 60)
    
    try:
        # 设置随机种子
        np.random.seed(42)
        
        # 导入PyTorch版本
        import torch
        torch.manual_seed(42)
        
        # 直接导入PyTorch版本的MultiheadAttention
        from unicore.modules.multihead_attention import MultiheadAttention as PT_MultiheadAttention
        
        # 创建PyTorch版本
        embed_dim = 32
        num_heads = 4
        seq_len = 6
        batch_size = 2
        
        pt_attention = PT_MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        # 创建测试数据 (seq_len, batch_size, embed_dim)
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        
        print(f"✅ PyTorch MultiheadAttention创建成功")
        print(f"   输入形状: {pt_input.shape}")
        
        # PyTorch前向传播
        with torch.no_grad():
            pt_output, pt_attn = pt_attention(pt_input, pt_input, pt_input, need_weights=True)
        
        print(f"   PyTorch输出形状: {pt_output.shape}")
        if pt_attn is not None:
            print(f"   PyTorch注意力权重形状: {pt_attn.shape}")
        
        # 导入MindSpore版本
        import mindspore as ms
        
        # 清除sys.path，重新设置以避免冲突
        ms_paths = [str(project_root), str(project_root / "unimol"), str(project_root / "unicore")]
        for path in ms_paths:
            if path not in sys.path:
                sys.path.insert(0, path)
        
        from unicore.modules.multihead_attention import MultiheadAttention as MS_MultiheadAttention
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建MindSpore版本
        ms_attention = MS_MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        print(f"✅ MindSpore MultiheadAttention创建成功")
        
        # 复制权重从PyTorch到MindSpore
        print("🔄 复制权重...")
        
        # 获取PyTorch权重
        pt_in_proj_weight = pt_attention.in_proj_weight.detach().cpu().numpy()
        pt_in_proj_bias = pt_attention.in_proj_bias.detach().cpu().numpy()
        pt_out_proj_weight = pt_attention.out_proj.weight.detach().cpu().numpy()
        pt_out_proj_bias = pt_attention.out_proj.bias.detach().cpu().numpy()
        
        # 设置MindSpore权重
        ms_attention.in_proj_weight.set_data(ms.Tensor(pt_in_proj_weight, dtype=ms.float32))
        ms_attention.in_proj_bias.set_data(ms.Tensor(pt_in_proj_bias, dtype=ms.float32))
        ms_attention.out_proj.weight.set_data(ms.Tensor(pt_out_proj_weight, dtype=ms.float32))
        ms_attention.out_proj.bias.set_data(ms.Tensor(pt_out_proj_bias, dtype=ms.float32))
        
        print("✅ 权重复制完成")
        
        # MindSpore前向传播
        ms_input = ms.Tensor(input_data)
        ms_output, ms_attn = ms_attention(ms_input, ms_input, ms_input, need_weights=True)
        
        print(f"   MindSpore输出形状: {ms_output.shape}")
        if ms_attn is not None:
            print(f"   MindSpore注意力权重形状: {ms_attn.shape}")
        
        # 精度对比
        print(f"\n🔍 精度对比:")
        output_ok, max_diff_out, _ = compare_tensors(pt_output, ms_output, "MultiheadAttention输出")
        
        attn_ok = True
        if pt_attn is not None and ms_attn is not None:
            attn_ok, max_diff_attn, _ = compare_tensors(pt_attn, ms_attn, "注意力权重", tolerance=1e-3)
        
        return output_ok and attn_ok
        
    except Exception as e:
        print(f"❌ MultiheadAttention精度测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gaussian_layer_precision():
    """测试GaussianLayer的精度对比"""
    print("\n🧪 测试GaussianLayer精度对比")
    print("=" * 60)
    
    try:
        # 设置随机种子
        np.random.seed(42)
        
        # 导入PyTorch版本
        import torch
        torch.manual_seed(42)
        
        # 重新设置路径导入PyTorch版本
        pt_unimol_path = str(project_root / "pytorch_unimol" / "unimol")
        if pt_unimol_path not in sys.path:
            sys.path.insert(0, pt_unimol_path)
        
        from unimol.models.unimol import GaussianLayer as PT_GaussianLayer
        
        # 创建PyTorch版本
        K = 128
        edge_types = 1
        
        pt_gaussian = PT_GaussianLayer(K, edge_types)
        
        # 创建测试数据
        batch_size = 2
        num_edges = 10
        distance_data = np.random.uniform(0.5, 5.0, (batch_size, num_edges)).astype(np.float32)
        edge_type_data = np.zeros((batch_size, num_edges), dtype=np.int64)  # PyTorch用int64
        
        pt_distance = torch.from_numpy(distance_data)
        pt_edge_type = torch.from_numpy(edge_type_data)
        
        print(f"✅ PyTorch GaussianLayer创建成功")
        print(f"   输入距离形状: {pt_distance.shape}")
        print(f"   输入边类型形状: {pt_edge_type.shape}")
        
        # PyTorch前向传播
        with torch.no_grad():
            pt_output = pt_gaussian(pt_distance, pt_edge_type)
        
        print(f"   PyTorch输出形状: {pt_output.shape}")
        
        # 导入MindSpore版本
        import mindspore as ms
        
        # 重新设置路径导入MindSpore版本
        ms_unimol_path = str(project_root / "unimol")
        if ms_unimol_path not in sys.path:
            sys.path.insert(0, ms_unimol_path)
        
        from unimol.models.unimol import GaussianLayer as MS_GaussianLayer
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建MindSpore版本
        ms_gaussian = MS_GaussianLayer(K, edge_types)
        
        print(f"✅ MindSpore GaussianLayer创建成功")
        
        # 复制权重
        print("🔄 复制权重...")
        
        # PyTorch的GaussianLayer使用nn.Embedding，权重是.weight
        # MindSpore的GaussianLayer使用nn.Embedding，权重是.embedding_table
        pt_means_weight = pt_gaussian.means.weight.detach().cpu().numpy()
        pt_stds_weight = pt_gaussian.stds.weight.detach().cpu().numpy()
        
        ms_gaussian.means.embedding_table.set_data(ms.Tensor(pt_means_weight, dtype=ms.float32))
        ms_gaussian.stds.embedding_table.set_data(ms.Tensor(pt_stds_weight, dtype=ms.float32))
        
        print("✅ 权重复制完成")
        
        # MindSpore前向传播
        ms_distance = ms.Tensor(distance_data)
        ms_edge_type = ms.Tensor(edge_type_data.astype(np.int32))  # MindSpore用int32
        
        ms_output = ms_gaussian(ms_distance, ms_edge_type)
        
        print(f"   MindSpore输出形状: {ms_output.shape}")
        
        # 精度对比
        print(f"\n🔍 精度对比:")
        output_ok, max_diff, _ = compare_tensors(pt_output, ms_output, "GaussianLayer输出")
        
        return output_ok
        
    except Exception as e:
        print(f"❌ GaussianLayer精度测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_basic_components():
    """测试基础组件的精度对比"""
    print("\n🧪 测试基础组件精度对比")
    print("=" * 60)
    
    try:
        # 设置随机种子
        np.random.seed(42)
        
        # 测试LayerNorm
        print("📋 测试LayerNorm...")
        
        # 导入PyTorch版本
        import torch
        torch.manual_seed(42)
        
        embed_dim = 32
        pt_layernorm = torch.nn.LayerNorm(embed_dim)
        
        # 导入MindSpore版本
        import mindspore as ms
        from mindspore import nn as ms_nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        ms_layernorm = ms_nn.LayerNorm((embed_dim,))
        
        # 复制权重
        pt_weight = pt_layernorm.weight.detach().cpu().numpy()
        pt_bias = pt_layernorm.bias.detach().cpu().numpy()
        
        ms_layernorm.gamma.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
        ms_layernorm.beta.set_data(ms.Tensor(pt_bias, dtype=ms.float32))
        
        # 测试数据
        input_data = np.random.randn(2, 6, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        ms_input = ms.Tensor(input_data)
        
        # 前向传播
        with torch.no_grad():
            pt_output = pt_layernorm(pt_input)
        
        ms_output = ms_layernorm(ms_input)
        
        # 精度对比
        ln_ok, _, _ = compare_tensors(pt_output, ms_output, "LayerNorm输出")
        
        print(f"✅ LayerNorm测试: {'通过' if ln_ok else '失败'}")
        
        return ln_ok
        
    except Exception as e:
        print(f"❌ 基础组件测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 UniMol精度对比验证")
    print("直接使用pytorch_unimol和unimol目录中的实际模块")
    print("如果精度不对，就修改MindSpore版本的代码")
    print()
    
    # 测试基础组件
    basic_passed = test_basic_components()
    
    # 测试MultiheadAttention
    mha_passed = test_multihead_attention_precision()
    
    # 测试GaussianLayer
    gaussian_passed = test_gaussian_layer_precision()
    
    print("\n" + "🏆" * 60)
    print("UniMol精度对比验证总结")
    print("🏆" * 60)
    
    print(f"✅ 基础组件: {'通过' if basic_passed else '失败'}")
    print(f"✅ MultiheadAttention: {'通过' if mha_passed else '失败'}")
    print(f"✅ GaussianLayer: {'通过' if gaussian_passed else '失败'}")
    
    overall_passed = basic_passed and mha_passed and gaussian_passed
    
    if overall_passed:
        print(f"\n🎉 结论: UniMol精度验证通过！")
        print("✅ PyTorch和MindSpore版本的UniMol模块输出高度一致")
        print("✅ 可以放心使用MindSpore版本进行训练和推理")
        return 0
    else:
        print(f"\n⚠️  结论: 存在精度问题，需要修改MindSpore版本代码")
        print("❌ 请根据测试结果修复相应模块")
        print("❌ 修复后重新运行此测试")
        return 1

if __name__ == "__main__":
    exit(main()) 
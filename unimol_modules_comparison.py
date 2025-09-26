#!/usr/bin/env python3
"""
UniMol具体模块的PyTorch vs MindSpore精度对比
继续深入对比，遇到问题停下来让用户决策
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

def compare_multihead_attention():
    """对比MultiheadAttention模块"""
    print("🔬 MultiheadAttention模块对比")
    print("=" * 60)
    
    try:
        # 创建相同的测试数据
        np.random.seed(42)
        seq_len, batch_size, embed_dim = 6, 2, 32
        num_heads = 4
        
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        print(f"📊 输入数据形状: {input_data.shape} (seq_len, batch_size, embed_dim)")
        
        # PyTorch版本
        print("\n🔥 PyTorch MultiheadAttention:")
        import torch
        torch.manual_seed(42)
        
        pt_input = torch.from_numpy(input_data)
        pt_attention = torch.nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=False
        )
        
        # 固定权重
        with torch.no_grad():
            # 使用xavier初始化
            torch.nn.init.xavier_uniform_(pt_attention.in_proj_weight)
            torch.nn.init.zeros_(pt_attention.in_proj_bias)
            torch.nn.init.xavier_uniform_(pt_attention.out_proj.weight)
            torch.nn.init.zeros_(pt_attention.out_proj.bias)
            
            # 保存权重
            pt_in_proj_weight = pt_attention.in_proj_weight.clone()
            pt_in_proj_bias = pt_attention.in_proj_bias.clone()
            pt_out_proj_weight = pt_attention.out_proj.weight.clone()
            pt_out_proj_bias = pt_attention.out_proj.bias.clone()
        
        with torch.no_grad():
            pt_output, pt_attn = pt_attention(pt_input, pt_input, pt_input, need_weights=True)
        
        pt_output_np = pt_output.detach().cpu().numpy()
        pt_attn_np = pt_attn.detach().cpu().numpy() if pt_attn is not None else None
        
        print(f"   输出形状: {pt_output.shape}")
        print(f"   输出统计: 均值={np.mean(pt_output_np):.6f}, 标准差={np.std(pt_output_np):.6f}")
        if pt_attn_np is not None:
            print(f"   注意力权重形状: {pt_attn.shape}")
            print(f"   权重归一化: {np.allclose(np.sum(pt_attn_np, axis=-1), 1.0, atol=1e-6)}")
        
        # MindSpore版本
        print("\n⚡ MindSpore SelfMultiheadAttention:")
        import mindspore as ms
        
        try:
            from unicore.modules.multihead_attention import SelfMultiheadAttention
        except ImportError as e:
            print(f"❌ 无法导入MindSpore版本的MultiheadAttention: {e}")
            print("🛑 问题: MindSpore版本的MultiheadAttention导入失败")
            print("📝 可能的解决方案:")
            print("   1. 检查类名是否正确")
            print("   2. 检查模块路径是否正确")
            print("   3. 检查是否有其他导入冲突")
            print("\n⏸️  停下来让用户决策如何解决导入问题")
            return False
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        ms_attention = SelfMultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True
        )
        
        # 复制PyTorch的权重到MindSpore
        print("🔄 复制权重...")
        try:
            ms_attention.in_proj.weight.set_data(ms.Tensor(pt_in_proj_weight.numpy(), dtype=ms.float32))
            ms_attention.in_proj.bias.set_data(ms.Tensor(pt_in_proj_bias.numpy(), dtype=ms.float32))
            ms_attention.out_proj.weight.set_data(ms.Tensor(pt_out_proj_weight.numpy(), dtype=ms.float32))
            ms_attention.out_proj.bias.set_data(ms.Tensor(pt_out_proj_bias.numpy(), dtype=ms.float32))
            print("✅ 权重复制成功")
        except Exception as e:
            print(f"❌ 权重复制失败: {e}")
            print("🛑 问题: MindSpore版本的权重属性名可能不同")
            print("📝 需要检查MindSpore版本的权重属性名称")
            print("\n⏸️  停下来让用户决策如何解决权重复制问题")
            return False
        
        # 前向传播
        ms_input = ms.Tensor(input_data)
        try:
            ms_output, ms_attn_weights = ms_attention(ms_input, return_attn=True)
        except Exception as e:
            print(f"❌ MindSpore前向传播失败: {e}")
            print("🛑 问题: MindSpore版本的前向传播接口可能不同")
            print("📝 需要检查MindSpore版本的调用方式")
            print("\n⏸️  停下来让用户决策如何解决前向传播问题")
            return False
        
        ms_output_np = ms_output.asnumpy()
        ms_attn_np = ms_attn_weights.asnumpy() if ms_attn_weights is not None else None
        
        print(f"   输出形状: {ms_output.shape}")
        print(f"   输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        if ms_attn_np is not None:
            print(f"   注意力权重形状: {ms_attn_weights.shape}")
            print(f"   权重归一化: {np.allclose(np.sum(ms_attn_np, axis=-1), 1.0, atol=1e-6)}")
        
        # 精度对比
        print(f"\n🎯 精度对比:")
        output_diff = np.max(np.abs(pt_output_np - ms_output_np))
        output_mean_diff = np.mean(np.abs(pt_output_np - ms_output_np))
        
        print(f"   输出最大误差: {output_diff:.2e}")
        print(f"   输出平均误差: {output_mean_diff:.2e}")
        
        # 注意力权重对比
        attn_ok = True
        if pt_attn_np is not None and ms_attn_np is not None:
            attn_diff = np.max(np.abs(pt_attn_np - ms_attn_np))
            print(f"   注意力权重最大误差: {attn_diff:.2e}")
            attn_ok = attn_diff < 1e-3
        
        # 判断精度
        if output_diff < 1e-5:
            print(f"   ✅ MultiheadAttention精度优秀")
            return True
        elif output_diff < 1e-4:
            print(f"   ✅ MultiheadAttention精度良好")
            return True
        elif output_diff < 1e-3:
            print(f"   ⚠️  MultiheadAttention精度可接受")
            return True
        else:
            print(f"   ❌ MultiheadAttention精度不足")
            print("🛑 问题: MindSpore版本的MultiheadAttention与PyTorch差异过大")
            print(f"📝 最大误差 {output_diff:.2e} 超过了可接受范围 1e-3")
            print("\n⏸️  停下来让用户决策如何解决精度问题")
            return False
        
    except Exception as e:
        print(f"❌ MultiheadAttention对比过程中出现未预期错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n⏸️  停下来让用户决策如何解决此错误")
        return False

def compare_gaussian_layer():
    """对比GaussianLayer模块"""
    print("\n🔬 GaussianLayer模块对比")
    print("=" * 60)
    
    try:
        # 创建相同的测试数据
        np.random.seed(123)
        batch_size = 2
        num_edges = 8
        K = 64  # 使用较小的K便于调试
        edge_types = 1
        
        distance_data = np.random.uniform(0.5, 5.0, (batch_size, num_edges)).astype(np.float32)
        edge_type_data = np.zeros((batch_size, num_edges), dtype=np.int64)
        
        print(f"📊 输入数据:")
        print(f"   距离形状: {distance_data.shape}")
        print(f"   边类型形状: {edge_type_data.shape}")
        print(f"   距离范围: [{np.min(distance_data):.3f}, {np.max(distance_data):.3f}]")
        
        # PyTorch版本
        print("\n🔥 PyTorch GaussianLayer:")
        import torch
        torch.manual_seed(123)
        
        try:
            from pytorch_unimol.unimol.unimol.models.unimol import GaussianLayer as PT_GaussianLayer
        except ImportError as e:
            print(f"❌ 无法导入PyTorch版本的GaussianLayer: {e}")
            print("🛑 问题: PyTorch版本的GaussianLayer导入失败")
            print("📝 可能需要检查PyTorch版本的模块路径")
            print("\n⏸️  停下来让用户决策如何解决PyTorch GaussianLayer导入问题")
            return False
        
        pt_gaussian = PT_GaussianLayer(K, edge_types)
        
        pt_distance = torch.from_numpy(distance_data)
        pt_edge_type = torch.from_numpy(edge_type_data)
        
        with torch.no_grad():
            pt_output = pt_gaussian(pt_distance, pt_edge_type)
        
        pt_output_np = pt_output.detach().cpu().numpy()
        
        print(f"   输出形状: {pt_output.shape}")
        print(f"   输出统计: 均值={np.mean(pt_output_np):.6f}, 标准差={np.std(pt_output_np):.6f}")
        print(f"   输出范围: [{np.min(pt_output_np):.6f}, {np.max(pt_output_np):.6f}]")
        print(f"   非负性: {(pt_output_np >= 0).all()}")
        
        # 保存PyTorch的权重
        pt_means_weight = pt_gaussian.means.weight.detach().cpu().numpy()
        pt_stds_weight = pt_gaussian.stds.weight.detach().cpu().numpy()
        pt_mul_weight = pt_gaussian.mul.weight.detach().cpu().numpy()
        pt_bias_weight = pt_gaussian.bias.weight.detach().cpu().numpy()
        
        # MindSpore版本
        print("\n⚡ MindSpore GaussianLayer:")
        import mindspore as ms
        
        try:
            from unimol.models.unimol import GaussianLayer as MS_GaussianLayer
        except ImportError as e:
            print(f"❌ 无法导入MindSpore版本的GaussianLayer: {e}")
            print("🛑 问题: MindSpore版本的GaussianLayer导入失败")
            print("\n⏸️  停下来让用户决策如何解决MindSpore GaussianLayer导入问题")
            return False
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(123)
        
        ms_gaussian = MS_GaussianLayer(K, edge_types)
        
        # 复制PyTorch的权重到MindSpore
        print("🔄 复制权重...")
        try:
            ms_gaussian.means.embedding_table.set_data(ms.Tensor(pt_means_weight, dtype=ms.float32))
            ms_gaussian.stds.embedding_table.set_data(ms.Tensor(pt_stds_weight, dtype=ms.float32))
            ms_gaussian.mul.embedding_table.set_data(ms.Tensor(pt_mul_weight, dtype=ms.float32))
            ms_gaussian.bias.embedding_table.set_data(ms.Tensor(pt_bias_weight, dtype=ms.float32))
            print("✅ 权重复制成功")
        except Exception as e:
            print(f"❌ 权重复制失败: {e}")
            print("🛑 问题: MindSpore版本的GaussianLayer权重属性可能不同")
            print("\n⏸️  停下来让用户决策如何解决GaussianLayer权重复制问题")
            return False
        
        # 前向传播
        ms_distance = ms.Tensor(distance_data)
        ms_edge_type = ms.Tensor(edge_type_data.astype(np.int32))  # MindSpore使用int32
        
        try:
            ms_output = ms_gaussian(ms_distance, ms_edge_type)
        except Exception as e:
            print(f"❌ MindSpore GaussianLayer前向传播失败: {e}")
            print("🛑 问题: MindSpore版本的GaussianLayer前向传播出错")
            print("\n⏸️  停下来让用户决策如何解决GaussianLayer前向传播问题")
            return False
        
        ms_output_np = ms_output.asnumpy()
        
        print(f"   输出形状: {ms_output.shape}")
        print(f"   输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        print(f"   输出范围: [{np.min(ms_output_np):.6f}, {np.max(ms_output_np):.6f}]")
        print(f"   非负性: {(ms_output_np >= 0).all()}")
        
        # 精度对比
        print(f"\n🎯 精度对比:")
        
        # 检查形状是否一致
        if pt_output_np.shape != ms_output_np.shape:
            print(f"❌ 输出形状不匹配: PyTorch={pt_output_np.shape}, MindSpore={ms_output_np.shape}")
            print("🛑 问题: PyTorch和MindSpore版本的GaussianLayer输出形状不同")
            print("\n⏸️  停下来让用户决策如何解决形状不匹配问题")
            return False
        
        output_diff = np.max(np.abs(pt_output_np - ms_output_np))
        output_mean_diff = np.mean(np.abs(pt_output_np - ms_output_np))
        relative_diff = output_diff / (np.max(np.abs(pt_output_np)) + 1e-8)
        
        print(f"   最大绝对误差: {output_diff:.2e}")
        print(f"   平均绝对误差: {output_mean_diff:.2e}")
        print(f"   最大相对误差: {relative_diff:.2e}")
        
        # 判断精度
        if output_diff < 1e-5:
            print(f"   ✅ GaussianLayer精度优秀")
            return True
        elif output_diff < 1e-4:
            print(f"   ✅ GaussianLayer精度良好")
            return True
        elif output_diff < 1e-3:
            print(f"   ⚠️  GaussianLayer精度可接受")
            return True
        else:
            print(f"   ❌ GaussianLayer精度不足")
            print("🛑 问题: MindSpore版本的GaussianLayer与PyTorch差异过大")
            print(f"📝 最大误差 {output_diff:.2e} 超过了可接受范围 1e-3")
            
            # 提供详细的调试信息
            print("\n📊 详细对比信息:")
            print(f"   PyTorch第一个样本前5个值: {pt_output_np[0, 0, :5]}")
            print(f"   MindSpore第一个样本前5个值: {ms_output_np[0, 0, :5]}")
            print(f"   差异: {np.abs(pt_output_np[0, 0, :5] - ms_output_np[0, 0, :5])}")
            
            print("\n⏸️  停下来让用户决策如何解决GaussianLayer精度问题")
            return False
        
    except Exception as e:
        print(f"❌ GaussianLayer对比过程中出现未预期错误: {e}")
        import traceback
        traceback.print_exc()
        print("\n⏸️  停下来让用户决策如何解决此错误")
        return False

def main():
    """主函数"""
    print("🎯 UniMol具体模块精度对比")
    print("继续深入对比，遇到问题停下来让用户决策")
    print()
    
    # MultiheadAttention对比
    mha_passed = compare_multihead_attention()
    
    if not mha_passed:
        print("\n🛑 MultiheadAttention对比未通过，停止后续测试")
        return 1
    
    # GaussianLayer对比
    gaussian_passed = compare_gaussian_layer()
    
    if not gaussian_passed:
        print("\n🛑 GaussianLayer对比未通过，停止后续测试")
        return 1
    
    # 如果都通过了
    print("\n" + "🏆" * 60)
    print("UniMol模块精度对比结果")
    print("🏆" * 60)
    
    print(f"✅ MultiheadAttention: 通过")
    print(f"✅ GaussianLayer: 通过")
    
    print(f"\n🎉 结论: UniMol核心模块精度验证通过！")
    print("✅ 可以继续测试完整模型")
    
    return 0

if __name__ == "__main__":
    exit(main()) 
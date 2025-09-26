#!/usr/bin/env python3
"""
修正的GaussianLayer测试脚本，使用正确的输入形状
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

def test_gaussian_layer_with_correct_shapes():
    """使用正确的输入形状测试GaussianLayer"""
    print("🎯 修正的GaussianLayer精度测试")
    print("使用正确的输入形状: (batch_size, num_atoms, num_atoms)")
    print("=" * 60)
    
    # 创建正确的测试数据
    np.random.seed(42)
    batch_size = 2
    num_atoms = 4  # 较小的原子数便于调试
    K = 16
    edge_types = 1
    
    # 距离矩阵：(batch_size, num_atoms, num_atoms)
    distance_data = np.random.uniform(0.5, 5.0, (batch_size, num_atoms, num_atoms)).astype(np.float32)
    # 对角线设为0（原子与自己的距离）
    for i in range(num_atoms):
        distance_data[:, i, i] = 0.0
    
    # 边类型矩阵：(batch_size, num_atoms, num_atoms)
    edge_type_data = np.zeros((batch_size, num_atoms, num_atoms), dtype=np.int64)
    
    print(f"📊 输入数据:")
    print(f"   距离矩阵形状: {distance_data.shape}")
    print(f"   边类型矩阵形状: {edge_type_data.shape}")
    print(f"   距离范围: [{distance_data.min():.3f}, {distance_data.max():.3f}]")
    print(f"   K (高斯核数): {K}")
    
    # PyTorch版本测试
    print(f"\n🔥 PyTorch GaussianLayer测试:")
    import torch
    torch.manual_seed(42)
    
    from pytorch_unimol.unimol.unimol.models.unimol import GaussianLayer as PT_GaussianLayer
    
    pt_gaussian = PT_GaussianLayer(K, edge_types)
    
    pt_distance = torch.from_numpy(distance_data)
    pt_edge_type = torch.from_numpy(edge_type_data)
    
    # 保存权重
    with torch.no_grad():
        # 固定初始化
        torch.nn.init.uniform_(pt_gaussian.means.weight, 0, 3)
        torch.nn.init.uniform_(pt_gaussian.stds.weight, 0, 3)
        torch.nn.init.constant_(pt_gaussian.bias.weight, 0)
        torch.nn.init.constant_(pt_gaussian.mul.weight, 1)
        
        pt_means_weight = pt_gaussian.means.weight.clone()
        pt_stds_weight = pt_gaussian.stds.weight.clone()
        pt_mul_weight = pt_gaussian.mul.weight.clone()
        pt_bias_weight = pt_gaussian.bias.weight.clone()
        
        pt_output = pt_gaussian(pt_distance, pt_edge_type)
    
    print(f"   输出形状: {pt_output.shape}")
    print(f"   输出统计: 均值={pt_output.mean():.6f}, 标准差={pt_output.std():.6f}")
    print(f"   输出范围: [{pt_output.min():.6f}, {pt_output.max():.6f}]")
    
    # MindSpore版本测试
    print(f"\n⚡ MindSpore GaussianLayer测试:")
    import mindspore as ms
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    from unimol.models.unimol import GaussianLayer as MS_GaussianLayer
    
    ms_gaussian = MS_GaussianLayer(K, edge_types)
    
    # 复制权重
    ms_gaussian.means.embedding_table.set_data(ms.Tensor(pt_means_weight.numpy(), dtype=ms.float32))
    ms_gaussian.stds.embedding_table.set_data(ms.Tensor(pt_stds_weight.numpy(), dtype=ms.float32))
    ms_gaussian.mul.embedding_table.set_data(ms.Tensor(pt_mul_weight.numpy(), dtype=ms.float32))
    ms_gaussian.bias.embedding_table.set_data(ms.Tensor(pt_bias_weight.numpy(), dtype=ms.float32))
    
    ms_distance = ms.Tensor(distance_data)
    ms_edge_type = ms.Tensor(edge_type_data.astype(np.int32))
    
    ms_output = ms_gaussian(ms_distance, ms_edge_type)
    
    print(f"   输出形状: {ms_output.shape}")
    ms_output_np = ms_output.asnumpy()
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
            print(f"   ✅ GaussianLayer精度优秀")
            return True
        elif max_diff < 1e-4:
            print(f"   ✅ GaussianLayer精度良好")
            return True
        elif max_diff < 1e-3:
            print(f"   ⚠️  GaussianLayer精度可接受")
            return True
        else:
            print(f"   ❌ GaussianLayer精度不足")
            return False
    else:
        print(f"   ❌ 输出形状不匹配: PyTorch={pt_output_np.shape}, MindSpore={ms_output_np.shape}")
        return False

def debug_mindspore_implementation():
    """调试MindSpore实现的关键差异"""
    print(f"\n🔧 调试MindSpore实现差异:")
    print("=" * 40)
    
    # 检查expand vs tile的差异
    import torch
    import mindspore as ms
    
    # 测试expand vs tile
    print("测试expand vs tile的差异:")
    test_data = np.array([[[[1.0]]], [[[2.0]]]]).astype(np.float32)  # (2, 1, 1, 1)
    
    # PyTorch expand
    pt_data = torch.from_numpy(test_data)
    pt_expanded = pt_data.expand(-1, -1, -1, 4)
    print(f"   PyTorch expand: {test_data.shape} -> {pt_expanded.shape}")
    print(f"   PyTorch结果: {pt_expanded[0, 0, 0, :]}")
    
    # MindSpore tile
    ms_data = ms.Tensor(test_data)
    ms_tiled = ms.ops.tile(ms_data, (1, 1, 1, 4))
    print(f"   MindSpore tile: {test_data.shape} -> {ms_tiled.shape}")
    print(f"   MindSpore结果: {ms_tiled[0, 0, 0, :]}")
    
    # 检查是否相等
    diff = np.max(np.abs(pt_expanded.numpy() - ms_tiled.asnumpy()))
    print(f"   expand vs tile差异: {diff:.2e}")
    
    return diff < 1e-8

def main():
    """主函数"""
    print("🎯 修正的GaussianLayer精度对比")
    print("解决输入形状问题并对比实现差异")
    print()
    
    # 测试expand vs tile差异
    expand_tile_ok = debug_mindspore_implementation()
    
    if not expand_tile_ok:
        print("❌ expand和tile行为不一致，需要修正MindSpore实现")
        return 1
    
    # 测试GaussianLayer精度
    gaussian_ok = test_gaussian_layer_with_correct_shapes()
    
    if gaussian_ok:
        print(f"\n🎉 结论: GaussianLayer精度验证通过！")
        print("✅ 可以继续测试完整模型")
        return 0
    else:
        print(f"\n❌ 结论: GaussianLayer精度验证失败")
        print("需要进一步调试MindSpore实现")
        return 1

if __name__ == "__main__":
    exit(main()) 
#!/usr/bin/env python3
"""
简化的GaussianLayer测试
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
sys.path.insert(0, str(project_root / "unimol"))

def test_gaussian_layer():
    """测试GaussianLayer的基本功能"""
    print("=== 测试GaussianLayer ===")
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建层
        K = 16
        edge_types = 32
        gaussian_layer = GaussianLayer(K, edge_types)
        
        # 创建测试数据
        batch_size = 2
        n_atoms = 5
        
        np.random.seed(42)
        x = np.random.uniform(0, 5, (batch_size, n_atoms, n_atoms)).astype(np.float32)
        edge_type = np.random.randint(0, edge_types, (batch_size, n_atoms, n_atoms)).astype(np.int32)
        
        # MindSpore前向传播
        ms_x = ms.Tensor(x)
        ms_edge_type = ms.Tensor(edge_type)
        
        ms_output = gaussian_layer(ms_x, ms_edge_type)
        ms_np = ms_output.asnumpy()
        
        print(f"输入形状: {ms_x.shape}")
        print(f"边类型形状: {ms_edge_type.shape}")
        print(f"输出形状: {ms_np.shape}")
        print(f"输出统计: 均值={np.mean(ms_np):.6f}, 标准差={np.std(ms_np):.6f}")
        print(f"输出范围: [{np.min(ms_np):.6f}, {np.max(ms_np):.6f}]")
        
        # 检查输出是否合理（高斯函数输出应该是正数）
        if np.all(ms_np >= 0):
            print("✅ 输出值都为非负数（符合高斯函数特性）")
        else:
            print("❌ 输出中有负数（不符合高斯函数特性）")
            return False
        
        # 检查输出形状是否正确
        expected_shape = (batch_size, n_atoms, n_atoms, K)
        if ms_np.shape == expected_shape:
            print(f"✅ 输出形状正确: {expected_shape}")
        else:
            print(f"❌ 输出形状错误: 期望{expected_shape}, 实际{ms_np.shape}")
            return False
        
        # 测试内部一致性 - 相同输入应产生相同输出
        ms_output2 = gaussian_layer(ms_x, ms_edge_type)
        ms_np2 = ms_output2.asnumpy()
        
        consistency_diff = np.max(np.abs(ms_np - ms_np2))
        print(f"相同输入的一致性误差: {consistency_diff:.2e}")
        
        if consistency_diff < 1e-6:
            print("✅ GaussianLayer内部一致性测试通过")
            return True
        else:
            print("❌ GaussianLayer内部一致性测试失败")
            return False
            
    except Exception as e:
        print(f"❌ GaussianLayer测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_different_inputs():
    """测试不同输入产生不同输出"""
    print("\n=== 测试不同输入 ===")
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
        # 创建层
        K = 8
        edge_types = 16
        gaussian_layer = GaussianLayer(K, edge_types)
        
        # 创建两组不同的测试数据
        np.random.seed(42)
        x1 = np.random.uniform(0, 3, (1, 3, 3)).astype(np.float32)
        edge_type1 = np.random.randint(0, edge_types, (1, 3, 3)).astype(np.int32)
        
        np.random.seed(123)  # 不同的随机种子
        x2 = np.random.uniform(1, 4, (1, 3, 3)).astype(np.float32)
        edge_type2 = np.random.randint(0, edge_types, (1, 3, 3)).astype(np.int32)
        
        # 前向传播
        ms_x1 = ms.Tensor(x1)
        ms_edge_type1 = ms.Tensor(edge_type1)
        ms_x2 = ms.Tensor(x2)
        ms_edge_type2 = ms.Tensor(edge_type2)
        
        output1 = gaussian_layer(ms_x1, ms_edge_type1).asnumpy()
        output2 = gaussian_layer(ms_x2, ms_edge_type2).asnumpy()
        
        # 计算差异
        diff = np.max(np.abs(output1 - output2))
        print(f"不同输入的输出差异: {diff:.6f}")
        
        if diff > 1e-3:
            print("✅ 不同输入产生不同输出")
            return True
        else:
            print("❌ 不同输入产生相似输出（可能有问题）")
            print(f"输出1统计: 均值={np.mean(output1):.6f}, 标准差={np.std(output1):.6f}")
            print(f"输出2统计: 均值={np.mean(output2):.6f}, 标准差={np.std(output2):.6f}")
            return False
            
    except Exception as e:
        print(f"❌ 不同输入测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_parameter_initialization():
    """测试参数初始化"""
    print("\n=== 测试参数初始化 ===")
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
        # 创建层
        K = 4
        edge_types = 8
        gaussian_layer = GaussianLayer(K, edge_types)
        
        # 检查参数形状
        means_shape = gaussian_layer.means.embedding_table.shape
        stds_shape = gaussian_layer.stds.embedding_table.shape
        mul_shape = gaussian_layer.mul.embedding_table.shape
        bias_shape = gaussian_layer.bias.embedding_table.shape
        
        print(f"means形状: {means_shape} (期望: (1, {K}))")
        print(f"stds形状: {stds_shape} (期望: (1, {K}))")
        print(f"mul形状: {mul_shape} (期望: ({edge_types}, 1))")
        print(f"bias形状: {bias_shape} (期望: ({edge_types}, 1))")
        
        # 检查形状是否正确
        shapes_correct = (
            means_shape == (1, K) and
            stds_shape == (1, K) and
            mul_shape == (edge_types, 1) and
            bias_shape == (edge_types, 1)
        )
        
        if shapes_correct:
            print("✅ 参数形状正确")
        else:
            print("❌ 参数形状不正确")
            return False
        
        # 检查参数值是否合理
        means_data = gaussian_layer.means.embedding_table.asnumpy()
        stds_data = gaussian_layer.stds.embedding_table.asnumpy()
        
        print(f"means统计: 均值={np.mean(means_data):.6f}, 标准差={np.std(means_data):.6f}")
        print(f"stds统计: 均值={np.mean(stds_data):.6f}, 标准差={np.std(stds_data):.6f}")
        
        # stds应该是正数
        if np.all(np.abs(stds_data) > 1e-5):
            print("✅ stds参数都是非零值")
            return True
        else:
            print("❌ stds参数包含接近零的值")
            return False
            
    except Exception as e:
        print(f"❌ 参数初始化测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🚀 开始GaussianLayer基础功能测试\n")
    
    results = []
    results.append(test_parameter_initialization())
    results.append(test_gaussian_layer())
    results.append(test_different_inputs())
    
    print("\n" + "="*50)
    print("📊 GaussianLayer测试总结")
    print("="*50)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 GaussianLayer基础功能测试通过！")
        return 0
    else:
        print("❌ 部分测试失败，需要进一步调试")
        return 1

if __name__ == "__main__":
    exit(main()) 
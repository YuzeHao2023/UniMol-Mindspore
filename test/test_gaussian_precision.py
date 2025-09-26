#!/usr/bin/env python3
"""
GaussianLayer精度对齐测试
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
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

def test_gaussian_function():
    """测试高斯函数本身"""
    print("=== 测试高斯函数 ===")
    
    try:
        # MindSpore版本
        import mindspore as ms
        from unimol.models.unimol import gaussian
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建测试数据
        x = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
        mean = np.array([1.0, 2.0], dtype=np.float32) 
        std = np.array([0.5, 1.0], dtype=np.float32)
        
        # MindSpore计算
        ms_x = ms.Tensor(x.reshape(1, 1, 1, 4))
        ms_mean = ms.Tensor(mean)
        ms_std = ms.Tensor(std)
        
        ms_result = gaussian(ms_x, ms_mean, ms_std)
        ms_np = ms_result.asnumpy()
        
        # 手动计算参考结果
        a = np.sqrt(2 * np.pi)
        ref_result = np.exp(-0.5 * ((x.reshape(1, 1, 1, 4) - mean.reshape(2)) / std.reshape(2))**2) / (a * std.reshape(2))
        
        max_diff = np.max(np.abs(ms_np.reshape(-1) - ref_result.reshape(-1)))
        print(f"高斯函数最大误差: {max_diff:.2e}")
        
        if max_diff < 1e-6:
            print("✅ 高斯函数测试通过")
            return True
        else:
            print("❌ 高斯函数测试失败")
            print(f"MindSpore结果: {ms_np.reshape(-1)}")
            print(f"参考结果: {ref_result.reshape(-1)}")
            return False
            
    except Exception as e:
        print(f"❌ 高斯函数测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gaussian_layer():
    """测试完整的GaussianLayer"""
    print("\n=== 测试GaussianLayer ===")
    
    try:
        # MindSpore版本
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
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
        
        # 检查不同输入的输出是否不同
        np.random.seed(123)  # 不同的随机种子
        x2 = np.random.uniform(0, 5, (batch_size, n_atoms, n_atoms)).astype(np.float32)
        ms_x2 = ms.Tensor(x2)
        ms_output2 = gaussian_layer(ms_x2, ms_edge_type)
        ms_np2 = ms_output2.asnumpy()
        
        diff = np.max(np.abs(ms_np - ms_np2))
        print(f"不同输入的输出差异: {diff:.6f}")
        
        if diff > 1e-3:
            print("✅ 不同输入产生不同输出")
        else:
            print("❌ 不同输入产生相似输出（可能有问题）")
            return False
            
        # 测试内部一致性 - 相同输入应产生相同输出
        ms_output3 = gaussian_layer(ms_x, ms_edge_type)
        ms_np3 = ms_output3.asnumpy()
        
        consistency_diff = np.max(np.abs(ms_np - ms_np3))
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

def test_edge_type_embedding():
    """测试边类型嵌入的正确性"""
    print("\n=== 测试边类型嵌入 ===")
    
    try:
        import mindspore as ms
        from unimol.models.unimol import GaussianLayer
        
        # 创建简单的测试
        K = 4
        edge_types = 8
        gaussian_layer = GaussianLayer(K, edge_types)
        
        # 创建简单测试数据
        x = np.ones((1, 2, 2), dtype=np.float32) * 2.0  # 固定距离
        edge_type1 = np.array([[[0, 1], [2, 3]]], dtype=np.int32)  # 不同边类型
        edge_type2 = np.array([[[0, 0], [0, 0]]], dtype=np.int32)  # 相同边类型
        
        # 测试不同边类型
        ms_x = ms.Tensor(x)
        ms_edge_type1 = ms.Tensor(edge_type1)
        ms_edge_type2 = ms.Tensor(edge_type2)
        
        output1 = gaussian_layer(ms_x, ms_edge_type1).asnumpy()
        output2 = gaussian_layer(ms_x, ms_edge_type2).asnumpy()
        
        print(f"不同边类型输出1: {output1[0,0,1,:4]}")  # 显示前4个特征
        print(f"不同边类型输出2: {output2[0,0,1,:4]}")  # 显示前4个特征
        
        # 不同边类型应该产生不同输出
        diff = np.max(np.abs(output1 - output2))
        print(f"不同边类型的输出差异: {diff:.6f}")
        
        if diff > 1e-3:
            print("✅ 边类型嵌入工作正常")
            return True
        else:
            print("❌ 边类型嵌入可能有问题")
            return False
            
    except Exception as e:
        print(f"❌ 边类型嵌入测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🚀 开始GaussianLayer精度对齐测试\n")
    
    results = []
    results.append(test_gaussian_function())
    results.append(test_gaussian_layer())
    results.append(test_edge_type_embedding())
    
    print("\n" + "="*50)
    print("📊 GaussianLayer测试总结")
    print("="*50)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 GaussianLayer精度测试通过！")
        return 0
    else:
        print("❌ 部分测试失败，需要进一步调试")
        return 1

if __name__ == "__main__":
    exit(main()) 
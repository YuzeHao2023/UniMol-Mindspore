#!/usr/bin/env python3
"""
LayerNorm层精度对比测试
验证PyTorch和MindSpore的LayerNorm层输出精度
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "precision_alignment" / "utils"))

from precision_utils import compare_tensors, print_comparison_result, print_summary, set_random_seed, create_test_data

def test_pytorch_layernorm():
    """测试PyTorch LayerNorm层"""
    print("🔥 测试PyTorch LayerNorm")
    
    try:
        import torch
        import torch.nn as nn
        
        set_random_seed(42)
        
        # 创建LayerNorm层
        normalized_shape = 64
        eps = 1e-5
        
        layernorm = nn.LayerNorm(normalized_shape, eps=eps)
        
        # 手动设置权重和偏置确保一致性
        with torch.no_grad():
            torch.nn.init.ones_(layernorm.weight)
            torch.nn.init.zeros_(layernorm.bias)
        
        # 测试输入
        input_tensor = torch.randn(2, 8, 64, dtype=torch.float32)
        
        # 前向传播
        with torch.no_grad():
            output = layernorm(input_tensor)
        
        print(f"✅ PyTorch LayerNorm创建成功")
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {layernorm.weight.shape}")
        print(f"   偏置形状: {layernorm.bias.shape}")
        
        return layernorm, input_tensor, output
        
    except Exception as e:
        print(f"❌ PyTorch LayerNorm测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_mindspore_layernorm(pt_layernorm=None, pt_input=None):
    """测试MindSpore LayerNorm层"""
    print("\n🔥 测试MindSpore LayerNorm")
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        set_random_seed(42)
        
        # 创建LayerNorm层
        normalized_shape = (64,)  # MindSpore需要tuple格式
        eps = 1e-5
        
        layernorm = nn.LayerNorm(normalized_shape, epsilon=eps)
        
        # 如果有PyTorch权重，复制过来
        if pt_layernorm is not None:
            try:
                pt_weight = pt_layernorm.weight.detach().cpu().numpy()
                pt_bias = pt_layernorm.bias.detach().cpu().numpy()
                
                layernorm.gamma.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                layernorm.beta.set_data(ms.Tensor(pt_bias, dtype=ms.float32))
                print("✅ 权重复制成功")
            except Exception as e:
                print(f"⚠️  权重复制失败，使用默认初始化: {e}")
        
        # 测试输入
        if pt_input is not None:
            input_tensor = ms.Tensor(pt_input.numpy(), dtype=ms.float32)
        else:
            input_data = np.random.randn(2, 8, 64).astype(np.float32)
            input_tensor = ms.Tensor(input_data)
        
        # 前向传播
        output = layernorm(input_tensor)
        
        print(f"✅ MindSpore LayerNorm创建成功")
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {layernorm.gamma.shape}")
        print(f"   偏置形状: {layernorm.beta.shape}")
        
        return layernorm, input_tensor, output
        
    except Exception as e:
        print(f"❌ MindSpore LayerNorm测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_layernorm_precision():
    """完整的LayerNorm精度测试"""
    print("🎯 LayerNorm层精度对比测试")
    print("=" * 60)
    
    # 测试PyTorch版本
    pt_layernorm, pt_input, pt_output = test_pytorch_layernorm()
    
    # 测试MindSpore版本
    ms_layernorm, ms_input, ms_output = test_mindspore_layernorm(pt_layernorm, pt_input)
    
    if pt_output is None or ms_output is None:
        print("❌ 无法进行精度对比，因为某个版本运行失败")
        return False
    
    # 精度对比
    print("\n🔍 精度对比分析")
    print("=" * 40)
    
    results = []
    
    # 比较输出
    result = compare_tensors(pt_output, ms_output, "LayerNorm输出")
    results.append(result)
    print_comparison_result(result)
    
    # 比较权重和偏置（如果权重复制成功）
    if pt_layernorm is not None and ms_layernorm is not None:
        try:
            # 权重对比
            pt_weight = pt_layernorm.weight.detach().cpu().numpy()
            ms_weight = ms_layernorm.gamma.asnumpy()
            
            weight_result = compare_tensors(pt_weight, ms_weight, "LayerNorm权重")
            results.append(weight_result)
            print_comparison_result(weight_result)
            
            # 偏置对比
            pt_bias = pt_layernorm.bias.detach().cpu().numpy()
            ms_bias = ms_layernorm.beta.asnumpy()
            
            bias_result = compare_tensors(pt_bias, ms_bias, "LayerNorm偏置")
            results.append(bias_result)
            print_comparison_result(bias_result)
            
        except Exception as e:
            print(f"⚠️  权重偏置对比失败: {e}")
    
    # 汇总结果
    summary = {
        'total': len(results),
        'passed': sum(1 for r in results if r['status'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE']),
        'failed': sum(1 for r in results if r['status'] == 'FAILED'),
        'pass_rate': 0,
        'status_counts': {},
        'results': results
    }
    
    summary['pass_rate'] = summary['passed'] / summary['total'] if summary['total'] > 0 else 0
    
    # 统计状态
    for res in summary['results']:
        status = res['status']
        summary['status_counts'][status] = summary['status_counts'].get(status, 0) + 1
    
    print_summary(summary, "LayerNorm层精度对比")
    
    return summary['pass_rate'] >= 0.7

def test_layernorm_edge_cases():
    """测试LayerNorm的边界情况"""
    print("\n🧪 LayerNorm边界情况测试")
    print("=" * 40)
    
    test_cases = [
        {
            'name': '全零输入',
            'input_data': np.zeros((2, 4, 32), dtype=np.float32)
        },
        {
            'name': '极小值输入',
            'input_data': np.full((2, 4, 32), 1e-8, dtype=np.float32)
        },
        {
            'name': '极大值输入',
            'input_data': np.full((2, 4, 32), 1e3, dtype=np.float32)
        },
        {
            'name': '混合值输入',
            'input_data': np.random.randn(2, 4, 32).astype(np.float32) * 100
        }
    ]
    
    all_passed = True
    
    for i, case in enumerate(test_cases):
        print(f"\n📋 边界情况 {i+1}: {case['name']}")
        print("-" * 30)
        
        try:
            # PyTorch版本
            import torch
            import torch.nn as nn
            
            set_random_seed(42)
            
            pt_layernorm = nn.LayerNorm(32, eps=1e-5)
            pt_input = torch.from_numpy(case['input_data'])
            
            with torch.no_grad():
                pt_output = pt_layernorm(pt_input)
            
            # MindSpore版本
            import mindspore as ms
            from mindspore import nn as ms_nn
            
            ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
            
            ms_layernorm = ms_nn.LayerNorm((32,), epsilon=1e-5)
            
            # 复制权重
            pt_weight = pt_layernorm.weight.detach().cpu().numpy()
            pt_bias = pt_layernorm.bias.detach().cpu().numpy()
            ms_layernorm.gamma.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
            ms_layernorm.beta.set_data(ms.Tensor(pt_bias, dtype=ms.float32))
            
            ms_input = ms.Tensor(case['input_data'])
            ms_output = ms_layernorm(ms_input)
            
            # 精度对比
            result = compare_tensors(pt_output, ms_output, f"{case['name']}输出")
            print_comparison_result(result)
            
            # 检查输出是否有NaN或Inf
            pt_np = pt_output.numpy()
            ms_np = ms_output.asnumpy()
            
            if np.isnan(pt_np).any() or np.isnan(ms_np).any():
                print("⚠️  输出包含NaN值")
            if np.isinf(pt_np).any() or np.isinf(ms_np).any():
                print("⚠️  输出包含Inf值")
            
            if result['status'] == 'FAILED':
                all_passed = False
            
        except Exception as e:
            print(f"❌ {case['name']}测试失败: {e}")
            all_passed = False
    
    return all_passed

def main():
    """主函数"""
    print("🎯 LayerNorm层精度对齐验证")
    print("验证PyTorch和MindSpore LayerNorm层的数值精度")
    print()
    
    # 基础精度测试
    basic_passed = test_layernorm_precision()
    
    # 边界情况测试
    edge_cases_passed = test_layernorm_edge_cases()
    
    print("\n" + "🏆" * 60)
    print("LayerNorm层精度验证总结")
    print("🏆" * 60)
    
    print(f"✅ 基础精度测试: {'通过' if basic_passed else '失败'}")
    print(f"✅ 边界情况测试: {'通过' if edge_cases_passed else '失败'}")
    
    overall_passed = basic_passed and edge_cases_passed
    
    if overall_passed:
        print("\n🎉 结论: LayerNorm层精度对齐验证通过！")
        print("✅ PyTorch和MindSpore的LayerNorm层输出高度一致")
        print("✅ 在各种输入情况下都保持良好精度")
        print("✅ 可以进行下一步的模块验证")
        return 0
    else:
        print("\n⚠️  结论: LayerNorm层精度验证存在问题")
        print("❌ 需要进一步调试和优化")
        return 1

if __name__ == "__main__":
    exit(main()) 
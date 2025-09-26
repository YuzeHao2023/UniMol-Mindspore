#!/usr/bin/env python3
"""
Linear层精度对比测试 - 正确版本
正确理解MindSpore Dense层的权重形状和计算方式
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

from precision_utils import compare_tensors, print_comparison_result, print_summary, set_random_seed

def test_simple_equivalence():
    """测试简单的等价性验证"""
    print("🧪 简单等价性验证")
    print("=" * 40)
    
    try:
        # PyTorch版本
        import torch
        import torch.nn as nn
        
        set_random_seed(42)
        
        pt_linear = nn.Linear(4, 2, bias=True)
        
        # 设置权重和偏置
        with torch.no_grad():
            pt_linear.weight.data = torch.tensor([[1.0, 2.0, 3.0, 4.0],  # 输出1的权重
                                                 [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)  # 输出2的权重
            pt_linear.bias.data = torch.tensor([0.1, 0.2], dtype=torch.float32)
        
        pt_input = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
        
        with torch.no_grad():
            pt_output = pt_linear(pt_input)
        
        print(f"PyTorch:")
        print(f"  权重形状: {pt_linear.weight.shape}")
        print(f"  权重值:\n{pt_linear.weight}")
        print(f"  输出: {pt_output}")
        
        # MindSpore版本
        import mindspore as ms
        from mindspore import nn as ms_nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        ms_linear = ms_nn.Dense(4, 2, has_bias=True)
        
        print(f"\nMindSpore Dense默认权重形状: {ms_linear.weight.shape}")
        
        # 正确设置权重：MindSpore Dense权重应该与PyTorch相同
        pt_weight_np = pt_linear.weight.detach().cpu().numpy()
        pt_bias_np = pt_linear.bias.detach().cpu().numpy()
        
        # MindSpore Dense的权重形状也是(out_features, in_features)，与PyTorch相同
        ms_linear.weight.set_data(ms.Tensor(pt_weight_np, dtype=ms.float32))
        ms_linear.bias.set_data(ms.Tensor(pt_bias_np, dtype=ms.float32))
        
        ms_input = ms.Tensor(pt_input.numpy(), dtype=ms.float32)
        ms_output = ms_linear(ms_input)
        
        print(f"MindSpore:")
        print(f"  权重形状: {ms_linear.weight.shape}")
        print(f"  权重值:\n{ms_linear.weight.asnumpy()}")
        print(f"  输出: {ms_output.asnumpy()}")
        
        # 比较输出
        result = compare_tensors(pt_output, ms_output, "简单Linear输出")
        print_comparison_result(result)
        
        return result['status'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE']
        
    except Exception as e:
        print(f"❌ 简单等价性测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_pytorch_linear():
    """测试PyTorch Linear层"""
    print("\n🔥 测试PyTorch Linear")
    
    try:
        import torch
        import torch.nn as nn
        
        set_random_seed(42)
        
        # 创建Linear层
        in_features = 64
        out_features = 32
        
        linear = nn.Linear(in_features, out_features, bias=True)
        
        # 手动设置权重和偏置确保一致性
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(linear.weight)
            torch.nn.init.zeros_(linear.bias)
        
        # 测试输入
        input_tensor = torch.randn(2, 8, 64, dtype=torch.float32)
        
        # 前向传播
        with torch.no_grad():
            output = linear(input_tensor)
        
        print(f"✅ PyTorch Linear创建成功")
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {linear.weight.shape}")
        print(f"   偏置形状: {linear.bias.shape}")
        
        return linear, input_tensor, output
        
    except Exception as e:
        print(f"❌ PyTorch Linear测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_mindspore_linear(pt_linear=None, pt_input=None):
    """测试MindSpore Linear层"""
    print("\n🔥 测试MindSpore Linear")
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        set_random_seed(42)
        
        # 创建Linear层
        in_channels = 64
        out_channels = 32
        
        linear = nn.Dense(in_channels, out_channels, has_bias=True)
        
        print(f"   MindSpore Dense权重形状: {linear.weight.shape}")
        
        # 如果有PyTorch权重，直接复制（形状相同）
        if pt_linear is not None:
            try:
                pt_weight = pt_linear.weight.detach().cpu().numpy()
                pt_bias = pt_linear.bias.detach().cpu().numpy()
                
                print(f"   PyTorch权重形状: {pt_weight.shape}")
                
                # 直接复制，无需转置
                linear.weight.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                linear.bias.set_data(ms.Tensor(pt_bias, dtype=ms.float32))
                print("✅ 权重复制成功（无需转置）")
            except Exception as e:
                print(f"⚠️  权重复制失败，使用随机初始化: {e}")
                import traceback
                traceback.print_exc()
        
        # 测试输入
        if pt_input is not None:
            input_tensor = ms.Tensor(pt_input.numpy(), dtype=ms.float32)
        else:
            input_data = np.random.randn(2, 8, 64).astype(np.float32)
            input_tensor = ms.Tensor(input_data)
        
        # 前向传播
        output = linear(input_tensor)
        
        print(f"✅ MindSpore Linear创建成功")
        print(f"   输入形状: {input_tensor.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {linear.weight.shape}")
        print(f"   偏置形状: {linear.bias.shape}")
        
        return linear, input_tensor, output
        
    except Exception as e:
        print(f"❌ MindSpore Linear测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_linear_precision():
    """完整的Linear精度测试"""
    print("\n🎯 Linear层精度对比测试")
    print("=" * 60)
    
    # 测试PyTorch版本
    pt_linear, pt_input, pt_output = test_pytorch_linear()
    
    # 测试MindSpore版本
    ms_linear, ms_input, ms_output = test_mindspore_linear(pt_linear, pt_input)
    
    if pt_output is None or ms_output is None:
        print("❌ 无法进行精度对比，因为某个版本运行失败")
        return False
    
    # 精度对比
    print("\n🔍 精度对比分析")
    print("=" * 40)
    
    results = []
    
    # 比较输出
    result = compare_tensors(pt_output, ms_output, "Linear输出")
    results.append(result)
    print_comparison_result(result)
    
    # 比较权重和偏置（如果权重复制成功）
    if pt_linear is not None and ms_linear is not None:
        try:
            # 权重对比（直接对比，无需转置）
            pt_weight = pt_linear.weight.detach().cpu().numpy()
            ms_weight = ms_linear.weight.asnumpy()
            
            weight_result = compare_tensors(pt_weight, ms_weight, "Linear权重")
            results.append(weight_result)
            print_comparison_result(weight_result)
            
            # 偏置对比
            pt_bias = pt_linear.bias.detach().cpu().numpy()
            ms_bias = ms_linear.bias.asnumpy()
            
            bias_result = compare_tensors(pt_bias, ms_bias, "Linear偏置")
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
    
    print_summary(summary, "Linear层精度对比")
    
    return summary['pass_rate'] >= 0.7

def main():
    """主函数"""
    print("🎯 Linear层精度对齐验证 - 正确版本")
    print("验证PyTorch和MindSpore Linear层的数值精度")
    print()
    
    # 简单等价性测试
    simple_passed = test_simple_equivalence()
    
    if simple_passed:
        # 完整精度测试
        full_passed = test_linear_precision()
    else:
        full_passed = False
    
    print("\n" + "🏆" * 60)
    print("Linear层精度验证总结")
    print("🏆" * 60)
    
    print(f"✅ 简单等价性测试: {'通过' if simple_passed else '失败'}")
    print(f"✅ 完整精度测试: {'通过' if full_passed else '失败'}")
    
    overall_passed = simple_passed and full_passed
    
    if overall_passed:
        print("\n🎉 结论: Linear层精度对齐验证通过！")
        print("✅ PyTorch和MindSpore的Linear层输出高度一致")
        print("✅ 权重形状处理正确")
        print("✅ 可以进行下一步的模块验证")
        return 0
    else:
        print("\n⚠️  结论: Linear层精度验证存在问题")
        print("❌ 需要进一步调试和优化")
        return 1

if __name__ == "__main__":
    exit(main()) 
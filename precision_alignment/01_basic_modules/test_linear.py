#!/usr/bin/env python3
"""
Linear层精度对比测试
验证PyTorch和MindSpore的Linear层输出精度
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

def test_pytorch_linear():
    """测试PyTorch Linear层"""
    print("🔥 测试PyTorch Linear")
    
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
        
        # 如果有PyTorch权重，复制过来
        if pt_linear is not None:
            try:
                pt_weight = pt_linear.weight.detach().cpu().numpy()
                pt_bias = pt_linear.bias.detach().cpu().numpy()
                
                # 注意：PyTorch Linear权重是(out_features, in_features)
                # MindSpore Dense权重是(in_channels, out_channels)
                # 需要转置
                ms_weight = pt_weight.T  # 转置
                
                linear.weight.set_data(ms.Tensor(ms_weight, dtype=ms.float32))
                linear.bias.set_data(ms.Tensor(pt_bias, dtype=ms.float32))
                print("✅ 权重复制成功（已转置）")
            except Exception as e:
                print(f"⚠️  权重复制失败，使用随机初始化: {e}")
        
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
    print("🎯 Linear层精度对比测试")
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
            # 权重对比（需要转置MindSpore权重）
            pt_weight = pt_linear.weight.detach().cpu().numpy()
            ms_weight = ms_linear.weight.asnumpy().T  # 转置回来对比
            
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
    print("🎯 Linear层精度对齐验证")
    print("验证PyTorch和MindSpore Linear层的数值精度")
    print()
    
    # 基础精度测试
    basic_passed = test_linear_precision()
    
    print("\n" + "🏆" * 60)
    print("Linear层精度验证总结")
    print("🏆" * 60)
    
    print(f"✅ 基础精度测试: {'通过' if basic_passed else '失败'}")
    
    if basic_passed:
        print("\n🎉 结论: Linear层精度对齐验证通过！")
        print("✅ PyTorch和MindSpore的Linear层输出高度一致")
        print("✅ 权重转置处理正确")
        print("✅ 可以进行下一步的模块验证")
        return 0
    else:
        print("\n⚠️  结论: Linear层精度验证存在问题")
        print("❌ 需要进一步调试和优化")
        return 1

if __name__ == "__main__":
    exit(main()) 
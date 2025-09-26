#!/usr/bin/env python3
"""
调试MindSpore Dense层权重形状
"""

import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def debug_mindspore_dense():
    """调试MindSpore Dense层的权重形状和计算"""
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        print("🔍 调试MindSpore Dense层")
        print("=" * 40)
        
        # 创建简单的Dense层
        dense = nn.Dense(4, 2, has_bias=True)
        
        print(f"Dense层参数:")
        print(f"  in_channels: 4")
        print(f"  out_channels: 2")
        print(f"  权重形状: {dense.weight.shape}")
        print(f"  偏置形状: {dense.bias.shape}")
        
        # 设置权重和偏置
        weight_data = np.array([[1.0, 5.0],  # 第1个输入特征的权重
                               [2.0, 6.0],  # 第2个输入特征的权重
                               [3.0, 7.0],  # 第3个输入特征的权重
                               [4.0, 8.0]], dtype=np.float32)  # 第4个输入特征的权重
        
        bias_data = np.array([0.1, 0.2], dtype=np.float32)
        
        dense.weight.set_data(ms.Tensor(weight_data))
        dense.bias.set_data(ms.Tensor(bias_data))
        
        print(f"设置权重:")
        print(f"  权重值:\n{dense.weight.asnumpy()}")
        print(f"  偏置值: {dense.bias.asnumpy()}")
        
        # 测试输入
        input_data = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
        input_tensor = ms.Tensor(input_data)
        
        print(f"输入:")
        print(f"  输入形状: {input_tensor.shape}")
        print(f"  输入值: {input_tensor.asnumpy()}")
        
        # 前向传播
        output = dense(input_tensor)
        
        print(f"输出:")
        print(f"  输出形状: {output.shape}")
        print(f"  输出值: {output.asnumpy()}")
        
        # 手动计算验证
        manual_output = np.dot(input_data, weight_data) + bias_data
        print(f"手动计算:")
        print(f"  np.dot(input, weight) + bias = {manual_output}")
        
        return True
        
    except Exception as e:
        print(f"❌ 调试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_pytorch_linear():
    """调试PyTorch Linear层的权重形状和计算"""
    try:
        import torch
        import torch.nn as nn
        
        print("\n🔍 调试PyTorch Linear层")
        print("=" * 40)
        
        # 创建简单的Linear层
        linear = nn.Linear(4, 2, bias=True)
        
        print(f"Linear层参数:")
        print(f"  in_features: 4")
        print(f"  out_features: 2")
        print(f"  权重形状: {linear.weight.shape}")
        print(f"  偏置形状: {linear.bias.shape}")
        
        # 设置权重和偏置
        with torch.no_grad():
            linear.weight.data = torch.tensor([[1.0, 2.0, 3.0, 4.0],  # 第1个输出的权重
                                              [5.0, 6.0, 7.0, 8.0]], dtype=torch.float32)  # 第2个输出的权重
            linear.bias.data = torch.tensor([0.1, 0.2], dtype=torch.float32)
        
        print(f"设置权重:")
        print(f"  权重值:\n{linear.weight}")
        print(f"  偏置值: {linear.bias}")
        
        # 测试输入
        input_data = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
        
        print(f"输入:")
        print(f"  输入形状: {input_data.shape}")
        print(f"  输入值: {input_data}")
        
        # 前向传播
        with torch.no_grad():
            output = linear(input_data)
        
        print(f"输出:")
        print(f"  输出形状: {output.shape}")
        print(f"  输出值: {output}")
        
        # 手动计算验证
        weight_np = linear.weight.detach().cpu().numpy()
        bias_np = linear.bias.detach().cpu().numpy()
        input_np = input_data.numpy()
        
        # PyTorch: output = input @ weight.T + bias
        manual_output = np.dot(input_np, weight_np.T) + bias_np
        print(f"手动计算:")
        print(f"  np.dot(input, weight.T) + bias = {manual_output}")
        
        return linear, input_data, output
        
    except Exception as e:
        print(f"❌ 调试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def compare_implementations():
    """比较两种实现"""
    print("\n🔍 比较PyTorch和MindSpore实现")
    print("=" * 50)
    
    # PyTorch版本
    pt_linear, pt_input, pt_output = debug_pytorch_linear()
    
    # MindSpore版本
    ms_success = debug_mindspore_dense()
    
    if pt_linear is not None and ms_success:
        print("\n📊 权重形状分析:")
        print(f"  PyTorch Linear权重: {pt_linear.weight.shape} (out_features, in_features)")
        print(f"  MindSpore Dense权重: (4, 2) (in_channels, out_channels)")
        print("\n💡 结论:")
        print("  PyTorch: output = input @ weight.T + bias")
        print("  MindSpore: output = input @ weight + bias")
        print("  因此MindSpore权重应该是PyTorch权重的转置")

def main():
    """主函数"""
    print("🎯 MindSpore Dense层权重形状调试")
    print()
    
    debug_mindspore_dense()
    compare_implementations()

if __name__ == "__main__":
    main() 
#!/usr/bin/env python3
"""
简化的精度对齐测试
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

def test_embedding():
    """测试Embedding层精度"""
    print("=== 测试Embedding层 ===")
    
    try:
        # MindSpore
        import mindspore as ms
        from mindspore.nn import Embedding as MSEmbedding
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # PyTorch
        import torch
        import torch.nn as nn
        torch.manual_seed(42)
        
        # 参数
        vocab_size = 50
        embed_dim = 32
        
        # 相同的初始化权重
        init_weight = np.random.normal(0, 0.02, (vocab_size, embed_dim)).astype(np.float32)
        
        # MindSpore版本
        ms_embed = MSEmbedding(vocab_size, embed_dim)
        ms_embed.embedding_table.set_data(ms.Tensor(init_weight))
        
        # PyTorch版本
        torch_embed = nn.Embedding(vocab_size, embed_dim)
        torch_embed.weight.data = torch.from_numpy(init_weight)
        
        # 测试输入
        input_ids = np.array([[1, 5, 10, 20]], dtype=np.int32)
        
        # 前向传播
        ms_input = ms.Tensor(input_ids)
        torch_input = torch.from_numpy(input_ids).long()
        
        ms_output = ms_embed(ms_input)
        torch_output = torch_embed(torch_input)
        
        # 比较
        ms_np = ms_output.asnumpy()
        torch_np = torch_output.detach().numpy()
        
        max_diff = np.max(np.abs(ms_np - torch_np))
        print(f"Embedding最大误差: {max_diff:.2e}")
        
        if max_diff < 1e-4:
            print("✅ Embedding精度测试通过")
            return True
        else:
            print("❌ Embedding精度测试失败")
            return False
            
    except Exception as e:
        print(f"❌ Embedding测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_layernorm():
    """测试LayerNorm层精度"""
    print("\n=== 测试LayerNorm层 ===")
    
    try:
        # MindSpore
        import mindspore as ms
        from mindspore.nn import LayerNorm as MSLayerNorm
        
        # PyTorch
        import torch
        import torch.nn as nn
        
        # 参数
        normalized_shape = 32
        
        # 相同的初始化
        weight_init = np.ones((normalized_shape,), dtype=np.float32)
        bias_init = np.zeros((normalized_shape,), dtype=np.float32)
        
        # MindSpore版本
        ms_ln = MSLayerNorm((normalized_shape,))
        ms_ln.gamma.set_data(ms.Tensor(weight_init))
        ms_ln.beta.set_data(ms.Tensor(bias_init))
        
        # PyTorch版本
        torch_ln = nn.LayerNorm(normalized_shape)
        torch_ln.weight.data = torch.from_numpy(weight_init)
        torch_ln.bias.data = torch.from_numpy(bias_init)
        
        # 测试输入
        input_data = np.random.normal(0, 1, (2, 5, normalized_shape)).astype(np.float32)
        
        # 前向传播
        ms_input = ms.Tensor(input_data)
        torch_input = torch.from_numpy(input_data)
        
        ms_output = ms_ln(ms_input)
        torch_output = torch_ln(torch_input)
        
        # 比较
        ms_np = ms_output.asnumpy()
        torch_np = torch_output.detach().numpy()
        
        max_diff = np.max(np.abs(ms_np - torch_np))
        print(f"LayerNorm最大误差: {max_diff:.2e}")
        
        if max_diff < 1e-4:
            print("✅ LayerNorm精度测试通过")
            return True
        else:
            print("❌ LayerNorm精度测试失败")
            print(f"MindSpore输出均值: {np.mean(ms_np):.6f}")
            print(f"PyTorch输出均值: {np.mean(torch_np):.6f}")
            return False
            
    except Exception as e:
        print(f"❌ LayerNorm测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_linear():
    """测试Linear层精度"""
    print("\n=== 测试Linear层 ===")
    
    try:
        # MindSpore
        import mindspore as ms
        import mindspore.mint.nn as mint_nn
        
        # PyTorch
        import torch
        import torch.nn as nn
        
        # 参数
        in_features = 32
        out_features = 64
        
        # 相同的初始化
        weight_init = np.random.normal(0, 0.02, (out_features, in_features)).astype(np.float32)
        bias_init = np.zeros((out_features,), dtype=np.float32)
        
        # MindSpore版本
        ms_linear = mint_nn.Linear(in_features, out_features)
        ms_linear.weight.set_data(ms.Tensor(weight_init))
        ms_linear.bias.set_data(ms.Tensor(bias_init))
        
        # PyTorch版本
        torch_linear = nn.Linear(in_features, out_features)
        torch_linear.weight.data = torch.from_numpy(weight_init)
        torch_linear.bias.data = torch.from_numpy(bias_init)
        
        # 测试输入
        input_data = np.random.normal(0, 1, (2, 5, in_features)).astype(np.float32)
        
        # 前向传播
        ms_input = ms.Tensor(input_data)
        torch_input = torch.from_numpy(input_data)
        
        ms_output = ms_linear(ms_input)
        torch_output = torch_linear(torch_input)
        
        # 比较
        ms_np = ms_output.asnumpy()
        torch_np = torch_output.detach().numpy()
        
        max_diff = np.max(np.abs(ms_np - torch_np))
        print(f"Linear最大误差: {max_diff:.2e}")
        
        if max_diff < 1e-4:
            print("✅ Linear精度测试通过")
            return True
        else:
            print("❌ Linear精度测试失败")
            return False
            
    except Exception as e:
        print(f"❌ Linear测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🚀 开始基础层精度对齐测试\n")
    
    results = []
    results.append(test_embedding())
    results.append(test_layernorm())  
    results.append(test_linear())
    
    print("\n" + "="*40)
    print("📊 测试总结")
    print("="*40)
    
    passed = sum(results)
    total = len(results)
    
    print(f"通过: {passed}/{total}")
    
    if passed == total:
        print("🎉 所有基础层精度测试通过！")
        return 0
    else:
        print("❌ 部分测试失败，需要进一步调试")
        return 1

if __name__ == "__main__":
    exit(main()) 
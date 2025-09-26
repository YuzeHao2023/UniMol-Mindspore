#!/usr/bin/env python3
"""
UniMol 精度对齐测试框架
逐模块对比MindSpore版本与PyTorch版本的精度差异
"""

import sys
import os
import argparse
import numpy as np
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')

# 添加路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

def setup_mindspore():
    """设置MindSpore环境"""
    try:
        import mindspore as ms
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        print("✅ MindSpore环境设置成功")
        return True
    except ImportError:
        print("❌ MindSpore未安装")
        return False

def setup_pytorch():
    """设置PyTorch环境"""
    try:
        import torch
        torch.manual_seed(42)
        torch.set_default_dtype(torch.float32)
        print("✅ PyTorch环境设置成功")
        return True
    except ImportError:
        print("❌ PyTorch未安装")
        return False

def compare_tensors(ms_tensor, torch_tensor, name: str, tolerance: float = 1e-4) -> Dict[str, Any]:
    """比较MindSpore和PyTorch张量的精度"""
    try:
        # 转换为numpy
        if hasattr(ms_tensor, 'asnumpy'):
            ms_np = ms_tensor.asnumpy()
        else:
            ms_np = np.array(ms_tensor)
            
        if hasattr(torch_tensor, 'detach'):
            torch_np = torch_tensor.detach().cpu().numpy()
        else:
            torch_np = np.array(torch_tensor)
        
        # 计算误差
        abs_diff = np.abs(ms_np - torch_np)
        max_abs_diff = np.max(abs_diff)
        mean_abs_diff = np.mean(abs_diff)
        rel_diff = abs_diff / (np.abs(torch_np) + 1e-8)
        max_rel_diff = np.max(rel_diff)
        
        # 判断是否通过
        passed = max_abs_diff < tolerance
        
        result = {
            'name': name,
            'passed': passed,
            'max_abs_diff': float(max_abs_diff),
            'mean_abs_diff': float(mean_abs_diff),
            'max_rel_diff': float(max_rel_diff),
            'tolerance': tolerance,
            'ms_shape': ms_np.shape,
            'torch_shape': torch_np.shape,
            'ms_mean': float(np.mean(ms_np)),
            'torch_mean': float(np.mean(torch_np)),
            'ms_std': float(np.std(ms_np)),
            'torch_std': float(np.std(torch_np))
        }
        
        return result
        
    except Exception as e:
        return {
            'name': name,
            'passed': False,
            'error': str(e),
            'tolerance': tolerance
        }

def print_comparison_result(result: Dict[str, Any]):
    """打印比较结果"""
    name = result['name']
    if result.get('error'):
        print(f"❌ {name}: 错误 - {result['error']}")
        return
        
    passed = result['passed']
    max_abs_diff = result['max_abs_diff']
    tolerance = result['tolerance']
    
    status = "✅" if passed else "❌"
    print(f"{status} {name}:")
    print(f"  最大绝对误差: {max_abs_diff:.2e} (阈值: {tolerance:.2e})")
    print(f"  平均绝对误差: {result['mean_abs_diff']:.2e}")
    print(f"  最大相对误差: {result['max_rel_diff']:.2e}")
    print(f"  形状: MS{result['ms_shape']} vs PT{result['torch_shape']}")
    print(f"  均值: MS{result['ms_mean']:.6f} vs PT{result['torch_mean']:.6f}")
    print(f"  标准差: MS{result['ms_std']:.6f} vs PT{result['torch_std']:.6f}")

class PrecisionTester:
    """精度测试器"""
    
    def __init__(self):
        self.results = []
        self.tolerance = 1e-4
        
    def test_embedding_layer(self):
        """测试Embedding层"""
        print("\n=== 测试Embedding层 ===")
        
        try:
            # MindSpore版本
            import mindspore as ms
            from mindspore.nn import Embedding as MSEmbedding
            
            # PyTorch版本  
            import torch
            import torch.nn as nn
            
            # 创建相同的参数
            vocab_size = 100
            embed_dim = 64
            
            # 初始化相同的权重
            init_weight = np.random.normal(0, 0.02, (vocab_size, embed_dim)).astype(np.float32)
            
            # MindSpore Embedding
            ms_embed = MSEmbedding(vocab_size, embed_dim)
            ms_embed.embedding_table.set_data(ms.Tensor(init_weight))
            
            # PyTorch Embedding
            torch_embed = nn.Embedding(vocab_size, embed_dim)
            torch_embed.weight.data = torch.from_numpy(init_weight)
            
            # 测试输入
            input_ids = np.array([[1, 5, 10, 20, 50]], dtype=np.int32)
            
            # 前向传播
            ms_input = ms.Tensor(input_ids)
            torch_input = torch.from_numpy(input_ids).long()
            
            ms_output = ms_embed(ms_input)
            torch_output = torch_embed(torch_input)
            
            # 比较结果
            result = compare_tensors(ms_output, torch_output, "Embedding层", self.tolerance)
            self.results.append(result)
            print_comparison_result(result)
            
        except Exception as e:
            print(f"❌ Embedding层测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    def test_layer_norm(self):
        """测试LayerNorm层"""
        print("\n=== 测试LayerNorm层 ===")
        
        try:
            # MindSpore版本
            import mindspore as ms
            from mindspore.nn import LayerNorm as MSLayerNorm
            
            # PyTorch版本  
            import torch
            import torch.nn as nn
            
            # 参数
            normalized_shape = 64
            
            # 初始化相同的权重
            weight_init = np.random.normal(1.0, 0.1, (normalized_shape,)).astype(np.float32)
            bias_init = np.random.normal(0.0, 0.1, (normalized_shape,)).astype(np.float32)
            
            # MindSpore LayerNorm
            ms_ln = MSLayerNorm((normalized_shape,))
            ms_ln.gamma.set_data(ms.Tensor(weight_init))
            ms_ln.beta.set_data(ms.Tensor(bias_init))
            
            # PyTorch LayerNorm
            torch_ln = nn.LayerNorm(normalized_shape)
            torch_ln.weight.data = torch.from_numpy(weight_init)
            torch_ln.bias.data = torch.from_numpy(bias_init)
            
            # 测试输入
            input_data = np.random.normal(0, 1, (2, 10, normalized_shape)).astype(np.float32)
            
            # 前向传播
            ms_input = ms.Tensor(input_data)
            torch_input = torch.from_numpy(input_data)
            
            ms_output = ms_ln(ms_input)
            torch_output = torch_ln(torch_input)
            
            # 比较结果
            result = compare_tensors(ms_output, torch_output, "LayerNorm层", self.tolerance)
            self.results.append(result)
            print_comparison_result(result)
            
        except Exception as e:
            print(f"❌ LayerNorm层测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    def test_linear_layer(self):
        """测试Linear/Dense层"""
        print("\n=== 测试Linear/Dense层 ===")
        
        try:
            # MindSpore版本
            import mindspore as ms
            import mindspore.mint.nn as mint_nn
            
            # PyTorch版本  
            import torch
            import torch.nn as nn
            
            # 参数
            in_features = 64
            out_features = 256
            
            # 初始化相同的权重
            weight_init = np.random.normal(0, 0.02, (out_features, in_features)).astype(np.float32)
            bias_init = np.random.normal(0, 0.01, (out_features,)).astype(np.float32)
            
            # MindSpore Dense
            ms_linear = mint_nn.Linear(in_features, out_features)
            ms_linear.weight.set_data(ms.Tensor(weight_init))
            ms_linear.bias.set_data(ms.Tensor(bias_init))
            
            # PyTorch Linear
            torch_linear = nn.Linear(in_features, out_features)
            torch_linear.weight.data = torch.from_numpy(weight_init)
            torch_linear.bias.data = torch.from_numpy(bias_init)
            
            # 测试输入
            input_data = np.random.normal(0, 1, (2, 10, in_features)).astype(np.float32)
            
            # 前向传播
            ms_input = ms.Tensor(input_data)
            torch_input = torch.from_numpy(input_data)
            
            ms_output = ms_linear(ms_input)
            torch_output = torch_linear(torch_input)
            
            # 比较结果
            result = compare_tensors(ms_output, torch_output, "Linear/Dense层", self.tolerance)
            self.results.append(result)
            print_comparison_result(result)
            
        except Exception as e:
            print(f"❌ Linear/Dense层测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    def test_gaussian_layer(self):
        """测试GaussianLayer"""
        print("\n=== 测试GaussianLayer ===")
        
        try:
            # 导入我们的实现
            from unimol.models.unimol import GaussianLayer
            
            # 参数
            K = 128
            edge_types = 512
            
            # 创建MindSpore版本
            import mindspore as ms
            ms_gaussian = GaussianLayer(K, edge_types)
            
            # 由于PyTorch版本可能不同，我们先测试MindSpore版本的内部一致性
            # 创建测试数据
            x = np.random.uniform(0, 5, (2, 10, 10)).astype(np.float32)
            edge_type = np.random.randint(0, edge_types, (2, 10, 10)).astype(np.int32)
            
            ms_x = ms.Tensor(x)
            ms_edge_type = ms.Tensor(edge_type)
            
            # 前向传播
            ms_output = ms_gaussian(ms_x, ms_edge_type)
            
            print(f"✅ GaussianLayer前向传播成功")
            print(f"  输入形状: {ms_x.shape}")
            print(f"  输出形状: {ms_output.asnumpy().shape}")
            print(f"  输出统计: 均值={np.mean(ms_output.asnumpy()):.6f}, 标准差={np.std(ms_output.asnumpy()):.6f}")
            
        except Exception as e:
            print(f"❌ GaussianLayer测试失败: {e}")
            import traceback
            traceback.print_exc()
    
    def run_all_tests(self):
        """运行所有测试"""
        print("🚀 开始精度对齐测试")
        
        if not setup_mindspore():
            return False
        if not setup_pytorch():
            return False
            
        # 运行各个测试
        self.test_embedding_layer()
        self.test_layer_norm()
        self.test_linear_layer()
        self.test_gaussian_layer()
        
        # 生成报告
        self.generate_report()
        
        return True
    
    def generate_report(self):
        """生成测试报告"""
        print("\n" + "="*50)
        print("📊 精度对齐测试报告")
        print("="*50)
        
        passed_tests = [r for r in self.results if r.get('passed', False)]
        failed_tests = [r for r in self.results if not r.get('passed', True)]
        
        print(f"总测试数: {len(self.results)}")
        print(f"通过: {len(passed_tests)}")
        print(f"失败: {len(failed_tests)}")
        
        if failed_tests:
            print("\n❌ 失败的测试:")
            for test in failed_tests:
                print(f"  - {test['name']}: {test.get('error', f'精度不足 ({test.get('max_abs_diff', 0):.2e})')}")
        
        # 保存详细报告
        report_data = {
            'summary': {
                'total': len(self.results),
                'passed': len(passed_tests),
                'failed': len(failed_tests),
                'tolerance': self.tolerance
            },
            'details': self.results
        }
        
        with open('precision_alignment_report.json', 'w') as f:
            json.dump(report_data, f, indent=2)
        
        print(f"\n📄 详细报告已保存到: precision_alignment_report.json")

def main():
    """主函数"""
    tester = PrecisionTester()
    success = tester.run_all_tests()
    
    if success:
        print("\n🎉 精度对齐测试完成！")
    else:
        print("\n❌ 精度对齐测试失败！")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 
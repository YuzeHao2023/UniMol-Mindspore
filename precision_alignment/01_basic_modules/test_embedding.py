#!/usr/bin/env python3
"""
Embedding层精度对比测试
验证PyTorch和MindSpore的Embedding层输出精度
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

def test_pytorch_embedding():
    """测试PyTorch Embedding层"""
    print("🔥 测试PyTorch Embedding")
    
    try:
        import torch
        import torch.nn as nn
        
        set_random_seed(42)
        
        # 创建Embedding层
        vocab_size = 100
        embed_dim = 64
        padding_idx = 0
        
        embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        
        # 手动设置权重确保一致性
        with torch.no_grad():
            torch.nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
            embedding.weight[padding_idx].fill_(0)
        
        # 测试输入
        input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=torch.long)
        
        # 前向传播
        with torch.no_grad():
            output = embedding(input_ids)
        
        print(f"✅ PyTorch Embedding创建成功")
        print(f"   输入形状: {input_ids.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {embedding.weight.shape}")
        
        return embedding, input_ids, output
        
    except Exception as e:
        print(f"❌ PyTorch Embedding测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_mindspore_embedding(pt_embedding=None, pt_input=None):
    """测试MindSpore Embedding层"""
    print("\n🔥 测试MindSpore Embedding")
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        set_random_seed(42)
        
        # 创建Embedding层
        vocab_size = 100
        embed_dim = 64
        padding_idx = 0
        
        embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        
        # 如果有PyTorch权重，复制过来
        if pt_embedding is not None:
            try:
                pt_weight = pt_embedding.weight.detach().cpu().numpy()
                embedding.embedding_table.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                print("✅ 权重复制成功")
            except Exception as e:
                print(f"⚠️  权重复制失败，使用随机初始化: {e}")
                # 手动初始化确保一致性
                init_weight = np.random.normal(0.0, 0.02, (vocab_size, embed_dim)).astype(np.float32)
                init_weight[padding_idx] = 0.0
                embedding.embedding_table.set_data(ms.Tensor(init_weight))
        else:
            # 手动初始化确保一致性
            init_weight = np.random.normal(0.0, 0.02, (vocab_size, embed_dim)).astype(np.float32)
            init_weight[padding_idx] = 0.0
            embedding.embedding_table.set_data(ms.Tensor(init_weight))
        
        # 测试输入
        if pt_input is not None:
            input_ids = ms.Tensor(pt_input.numpy(), dtype=ms.int32)
        else:
            input_ids = ms.Tensor([[1, 2, 3, 0], [4, 5, 0, 0]], dtype=ms.int32)
        
        # 前向传播
        output = embedding(input_ids)
        
        print(f"✅ MindSpore Embedding创建成功")
        print(f"   输入形状: {input_ids.shape}")
        print(f"   输出形状: {output.shape}")
        print(f"   权重形状: {embedding.embedding_table.shape}")
        
        return embedding, input_ids, output
        
    except Exception as e:
        print(f"❌ MindSpore Embedding测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_embedding_precision():
    """完整的Embedding精度测试"""
    print("🎯 Embedding层精度对比测试")
    print("=" * 60)
    
    # 测试PyTorch版本
    pt_embedding, pt_input, pt_output = test_pytorch_embedding()
    
    # 测试MindSpore版本
    ms_embedding, ms_input, ms_output = test_mindspore_embedding(pt_embedding, pt_input)
    
    if pt_output is None or ms_output is None:
        print("❌ 无法进行精度对比，因为某个版本运行失败")
        return False
    
    # 精度对比
    print("\n🔍 精度对比分析")
    print("=" * 40)
    
    # 比较输出
    result = compare_tensors(pt_output, ms_output, "Embedding输出")
    print_comparison_result(result)
    
    # 比较权重（如果权重复制成功）
    if pt_embedding is not None and ms_embedding is not None:
        try:
            pt_weight = pt_embedding.weight.detach().cpu().numpy()
            ms_weight = ms_embedding.embedding_table.asnumpy()
            
            weight_result = compare_tensors(pt_weight, ms_weight, "Embedding权重")
            print_comparison_result(weight_result)
            
            # 汇总结果
            summary = {
                'total': 2,
                'passed': sum(1 for r in [result, weight_result] if r['status'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE']),
                'failed': sum(1 for r in [result, weight_result] if r['status'] == 'FAILED'),
                'pass_rate': 0,
                'status_counts': {},
                'results': [result, weight_result]
            }
            
        except Exception as e:
            print(f"⚠️  权重对比失败: {e}")
            summary = {
                'total': 1,
                'passed': 1 if result['status'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE'] else 0,
                'failed': 1 if result['status'] == 'FAILED' else 0,
                'pass_rate': 0,
                'status_counts': {},
                'results': [result]
            }
    else:
        summary = {
            'total': 1,
            'passed': 1 if result['status'] in ['EXCELLENT', 'GOOD', 'ACCEPTABLE'] else 0,
            'failed': 1 if result['status'] == 'FAILED' else 0,
            'pass_rate': 0,
            'status_counts': {},
            'results': [result]
        }
    
    summary['pass_rate'] = summary['passed'] / summary['total'] if summary['total'] > 0 else 0
    
    # 统计状态
    for res in summary['results']:
        status = res['status']
        summary['status_counts'][status] = summary['status_counts'].get(status, 0) + 1
    
    print_summary(summary, "Embedding层精度对比")
    
    return summary['pass_rate'] >= 0.7

def test_multiple_embedding_scenarios():
    """测试多种Embedding场景"""
    print("\n🧪 多场景Embedding测试")
    print("=" * 40)
    
    scenarios = [
        {
            'name': '小词汇表',
            'vocab_size': 20,
            'embed_dim': 16,
            'input_shape': (2, 3)
        },
        {
            'name': '中等词汇表',
            'vocab_size': 100,
            'embed_dim': 64,
            'input_shape': (4, 8)
        },
        {
            'name': '大词汇表',
            'vocab_size': 1000,
            'embed_dim': 128,
            'input_shape': (2, 16)
        }
    ]
    
    all_passed = True
    
    for i, scenario in enumerate(scenarios):
        print(f"\n📋 场景 {i+1}: {scenario['name']}")
        print("-" * 30)
        
        try:
            # PyTorch版本
            import torch
            import torch.nn as nn
            
            set_random_seed(42)
            
            pt_embedding = nn.Embedding(scenario['vocab_size'], scenario['embed_dim'], padding_idx=0)
            with torch.no_grad():
                torch.nn.init.normal_(pt_embedding.weight, mean=0.0, std=0.02)
                pt_embedding.weight[0].fill_(0)
            
            # 创建测试输入
            input_ids = np.random.randint(1, scenario['vocab_size'], scenario['input_shape']).astype(np.int32)
            # 添加一些padding
            input_ids[input_ids > scenario['vocab_size'] * 0.8] = 0
            
            pt_input = torch.from_numpy(input_ids).long()
            
            with torch.no_grad():
                pt_output = pt_embedding(pt_input)
            
            # MindSpore版本
            import mindspore as ms
            from mindspore import nn as ms_nn
            
            ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
            
            ms_embedding = ms_nn.Embedding(scenario['vocab_size'], scenario['embed_dim'], padding_idx=0)
            
            # 复制权重
            pt_weight = pt_embedding.weight.detach().cpu().numpy()
            ms_embedding.embedding_table.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
            
            ms_input = ms.Tensor(input_ids, dtype=ms.int32)
            ms_output = ms_embedding(ms_input)
            
            # 精度对比
            result = compare_tensors(pt_output, ms_output, f"{scenario['name']}输出")
            print_comparison_result(result)
            
            if result['status'] == 'FAILED':
                all_passed = False
            
        except Exception as e:
            print(f"❌ {scenario['name']}测试失败: {e}")
            all_passed = False
    
    return all_passed

def main():
    """主函数"""
    print("🎯 Embedding层精度对齐验证")
    print("验证PyTorch和MindSpore Embedding层的数值精度")
    print()
    
    # 基础精度测试
    basic_passed = test_embedding_precision()
    
    # 多场景测试
    scenarios_passed = test_multiple_embedding_scenarios()
    
    print("\n" + "🏆" * 60)
    print("Embedding层精度验证总结")
    print("🏆" * 60)
    
    print(f"✅ 基础精度测试: {'通过' if basic_passed else '失败'}")
    print(f"✅ 多场景测试: {'通过' if scenarios_passed else '失败'}")
    
    overall_passed = basic_passed and scenarios_passed
    
    if overall_passed:
        print("\n🎉 结论: Embedding层精度对齐验证通过！")
        print("✅ PyTorch和MindSpore的Embedding层输出高度一致")
        print("✅ 可以进行下一步的模块验证")
        return 0
    else:
        print("\n⚠️  结论: Embedding层精度验证存在问题")
        print("❌ 需要进一步调试和优化")
        return 1

if __name__ == "__main__":
    exit(main()) 
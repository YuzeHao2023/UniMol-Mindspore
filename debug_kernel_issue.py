#!/usr/bin/env python3
"""
调试MindSpore内核问题，找到根本原因
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
import argparse
warnings.filterwarnings('ignore')

# 添加路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))

def test_basic_operations():
    """测试基础操作找出问题根源"""
    print("🔍 调试MindSpore基础操作")
    print("=" * 50)
    
    import mindspore as ms
    import mindspore.mint as mint
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    
    try:
        # 测试基础张量操作
        print("1. 测试基础张量创建...")
        x = ms.Tensor([[1.0, 2.0, 3.0]], dtype=ms.float32)
        print(f"✅ 基础张量: {x}")
        
        # 测试形状获取
        print("2. 测试形状获取...")
        try:
            shape = x.shape
            print(f"✅ 形状获取成功: {shape}")
        except Exception as e:
            print(f"❌ 形状获取失败: {e}")
            return False
        
        # 测试asnumpy
        print("3. 测试asnumpy转换...")
        try:
            np_array = x.asnumpy()
            print(f"✅ asnumpy成功: {np_array}")
        except Exception as e:
            print(f"❌ asnumpy失败: {e}")
            return False
        
        # 测试where操作
        print("4. 测试mint.where操作...")
        try:
            mask = ms.Tensor([[True, False, True]], dtype=ms.bool_)
            fill_value = ms.Tensor(-999.0, dtype=ms.float32)
            result = mint.where(mask, fill_value, x)
            print(f"✅ where操作成功")
            result_np = result.asnumpy()
            print(f"✅ where结果: {result_np}")
        except Exception as e:
            print(f"❌ where操作失败: {e}")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ 基础操作测试失败: {e}")
        return False

def test_attention_step_by_step():
    """逐步测试注意力机制找出问题"""
    print("\n🔍 逐步测试注意力机制")
    print("=" * 50)
    
    try:
        import mindspore as ms
        import mindspore.mint as mint
        from mindspore import ops
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        # 简化的注意力测试
        batch_size = 1
        seq_len = 3
        embed_dim = 8
        
        print("1. 创建测试数据...")
        query = ms.Tensor(np.random.normal(0, 1, (batch_size, seq_len, embed_dim)), dtype=ms.float32)
        key = ms.Tensor(np.random.normal(0, 1, (batch_size, seq_len, embed_dim)), dtype=ms.float32)
        value = ms.Tensor(np.random.normal(0, 1, (batch_size, seq_len, embed_dim)), dtype=ms.float32)
        
        print("✅ 输入数据创建成功")
        
        print("2. 计算注意力分数...")
        # Q * K^T
        scores = ops.bmm(query, key.transpose(0, 2, 1))
        print("✅ 注意力分数计算成功")
        
        print("3. 应用softmax...")
        attn_weights = ops.softmax(scores, axis=-1)
        print("✅ Softmax计算成功")
        
        print("4. 计算输出...")
        output = ops.bmm(attn_weights, value)
        print("✅ 注意力输出计算成功")
        
        print("5. 获取结果...")
        try:
            output_shape = output.shape
            print(f"✅ 输出形状: {output_shape}")
            
            output_np = output.asnumpy()
            print(f"✅ 输出统计: 均值={np.mean(output_np):.6f}, 标准差={np.std(output_np):.6f}")
            
            return True
            
        except Exception as e:
            print(f"❌ 结果获取失败: {e}")
            return False
            
    except Exception as e:
        print(f"❌ 注意力测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_minimal_model():
    """测试最小化的模型"""
    print("\n🔍 测试最小化模型")
    print("=" * 50)
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        # 创建最简单的模型
        class MinimalModel(nn.Cell):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(10, 4)
                self.linear = nn.Dense(4, 4)
            
            def construct(self, x):
                emb = self.embedding(x)
                out = self.linear(emb)
                return out
        
        model = MinimalModel()
        
        # 测试数据
        input_ids = ms.Tensor([[1, 2, 3]], dtype=ms.int32)
        
        print("1. 模型前向传播...")
        output = model(input_ids)
        print("✅ 前向传播成功")
        
        print("2. 获取输出...")
        try:
            output_shape = output.shape
            print(f"✅ 输出形状: {output_shape}")
            
            output_np = output.asnumpy()
            print(f"✅ 输出数值获取成功")
            print(f"  统计: 均值={np.mean(output_np):.6f}")
            
            return True
            
        except Exception as e:
            print(f"❌ 输出获取失败: {e}")
            return False
            
    except Exception as e:
        print(f"❌ 最小模型测试失败: {e}")
        return False

def find_problematic_operation():
    """找出具体的问题操作"""
    print("\n🔍 定位问题操作")
    print("=" * 50)
    
    try:
        import mindspore as ms
        import mindspore.mint as mint
        from mindspore import ops
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        
        # 测试可能有问题的操作
        x = ms.Tensor([[1.0, 2.0]], dtype=ms.float32)
        
        operations_to_test = [
            ("zeros_like", lambda: ms.ops.zeros_like(x)),
            ("ones_like", lambda: ms.ops.ones_like(x)),
            ("mint.zeros_like", lambda: mint.zeros_like(x)),
            ("shape访问", lambda: x.shape),
            ("asnumpy", lambda: x.asnumpy()),
        ]
        
        for name, op in operations_to_test:
            try:
                print(f"测试 {name}...")
                result = op()
                print(f"✅ {name} 成功")
            except Exception as e:
                print(f"❌ {name} 失败: {e}")
                if "ZerosLikeExt" in str(e):
                    print(f"🎯 找到问题操作: {name}")
                    return name
        
        return None
        
    except Exception as e:
        print(f"❌ 问题定位失败: {e}")
        return None

def main():
    """主函数"""
    print("🔧 MindSpore内核问题深度调试")
    print("找出导致模型无法完整运行的根本原因")
    print()
    
    results = []
    
    # 1. 基础操作测试
    results.append(("基础操作", test_basic_operations()))
    
    # 2. 注意力机制测试
    results.append(("注意力机制", test_attention_step_by_step()))
    
    # 3. 最小模型测试
    results.append(("最小模型", test_minimal_model()))
    
    # 4. 问题操作定位
    problem_op = find_problematic_operation()
    
    print("\n" + "🔍" * 20)
    print("调试结果分析")
    print("🔍" * 20)
    
    for name, result in results:
        status = "✅" if result else "❌"
        print(f"{status} {name}")
    
    if problem_op:
        print(f"\n🎯 问题根源: {problem_op} 操作")
    
    passed = sum(r[1] for r in results)
    total = len(results)
    
    print(f"\n📊 测试通过率: {passed}/{total}")
    
    if passed == total:
        print("✅ 基础功能正常，问题可能在复杂模型中")
    elif passed > 0:
        print("⚠️  部分功能正常，存在特定问题")
    else:
        print("❌ 基础功能存在严重问题")
    
    print("\n💡 建议:")
    if passed == 0:
        print("  - 检查MindSpore安装")
        print("  - 尝试不同的设备目标")
        print("  - 检查环境依赖")
    else:
        print("  - 问题可能在特定算子")
        print("  - 尝试替代实现")
        print("  - 分步骤调试复杂模型")

if __name__ == "__main__":
    main() 
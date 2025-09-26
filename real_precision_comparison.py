#!/usr/bin/env python3
"""
真正的PyTorch vs MindSpore精度对比
必须与PyTorch版本进行直接数值对比
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加路径
project_root = Path(__file__).parent.absolute()

def test_basic_operations_comparison():
    """对比基础操作的精度"""
    print("🔬 基础操作精度对比")
    print("=" * 50)
    
    try:
        # 创建相同的测试数据
        np.random.seed(42)
        input_data = np.random.randn(2, 4, 8).astype(np.float32)
        
        print("📊 测试数据:")
        print(f"   形状: {input_data.shape}")
        print(f"   均值: {np.mean(input_data):.6f}")
        print(f"   标准差: {np.std(input_data):.6f}")
        
        # PyTorch版本
        print("\n🔥 PyTorch计算:")
        import torch
        torch.manual_seed(42)
        
        pt_input = torch.from_numpy(input_data)
        pt_layernorm = torch.nn.LayerNorm(8)
        
        # 设置相同权重
        with torch.no_grad():
            pt_layernorm.weight.fill_(1.0)
            pt_layernorm.bias.fill_(0.0)
        
        with torch.no_grad():
            pt_output = pt_layernorm(pt_input)
        
        pt_result = pt_output.detach().cpu().numpy()
        print(f"   PyTorch结果形状: {pt_result.shape}")
        print(f"   PyTorch结果统计: 均值={np.mean(pt_result):.6f}, 标准差={np.std(pt_result):.6f}")
        print(f"   PyTorch结果范围: [{np.min(pt_result):.6f}, {np.max(pt_result):.6f}]")
        
        # MindSpore版本
        print("\n⚡ MindSpore计算:")
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        ms_input = ms.Tensor(input_data)
        ms_layernorm = nn.LayerNorm((8,))
        
        # 设置相同权重
        ms_layernorm.gamma.set_data(ms.Tensor(np.ones(8, dtype=np.float32)))
        ms_layernorm.beta.set_data(ms.Tensor(np.zeros(8, dtype=np.float32)))
        
        ms_output = ms_layernorm(ms_input)
        ms_result = ms_output.asnumpy()
        
        print(f"   MindSpore结果形状: {ms_result.shape}")
        print(f"   MindSpore结果统计: 均值={np.mean(ms_result):.6f}, 标准差={np.std(ms_result):.6f}")
        print(f"   MindSpore结果范围: [{np.min(ms_result):.6f}, {np.max(ms_result):.6f}]")
        
        # 精度对比
        print(f"\n🎯 精度对比:")
        diff = np.abs(pt_result - ms_result)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        print(f"   最大误差: {max_diff:.2e}")
        print(f"   平均误差: {mean_diff:.2e}")
        print(f"   相对误差: {max_diff/np.max(np.abs(pt_result)):.2e}")
        
        # 判断精度
        if max_diff < 1e-5:
            print(f"   ✅ 精度优秀 (< 1e-5)")
            return True
        elif max_diff < 1e-4:
            print(f"   ✅ 精度良好 (< 1e-4)")
            return True
        elif max_diff < 1e-3:
            print(f"   ⚠️  精度可接受 (< 1e-3)")
            return True
        else:
            print(f"   ❌ 精度不足 (>= 1e-3)")
            return False
            
    except Exception as e:
        print(f"❌ 基础操作对比失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_attention_comparison():
    """对比注意力机制的精度"""
    print("\n🔬 注意力机制精度对比")
    print("=" * 50)
    
    try:
        # 创建相同的测试数据
        np.random.seed(123)
        batch_size, seq_len, embed_dim = 1, 4, 16
        
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        
        print("📊 测试数据:")
        print(f"   形状: {input_data.shape} (seq_len, batch_size, embed_dim)")
        
        # PyTorch版本
        print("\n🔥 PyTorch MultiheadAttention:")
        import torch
        torch.manual_seed(123)
        
        pt_input = torch.from_numpy(input_data)
        pt_attention = torch.nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=4,
            dropout=0.0,
            batch_first=False  # 使用(seq, batch, dim)格式
        )
        
        # 固定权重
        with torch.no_grad():
            torch.nn.init.xavier_uniform_(pt_attention.in_proj_weight)
            torch.nn.init.zeros_(pt_attention.in_proj_bias)
            torch.nn.init.xavier_uniform_(pt_attention.out_proj.weight)
            torch.nn.init.zeros_(pt_attention.out_proj.bias)
            
            # 保存权重用于MindSpore
            pt_in_proj_weight = pt_attention.in_proj_weight.clone()
            pt_in_proj_bias = pt_attention.in_proj_bias.clone()
            pt_out_proj_weight = pt_attention.out_proj.weight.clone()
            pt_out_proj_bias = pt_attention.out_proj.bias.clone()
        
        with torch.no_grad():
            pt_output, pt_attn = pt_attention(pt_input, pt_input, pt_input, need_weights=True)
        
        pt_output_np = pt_output.detach().cpu().numpy()
        pt_attn_np = pt_attn.detach().cpu().numpy() if pt_attn is not None else None
        
        print(f"   PyTorch输出形状: {pt_output.shape}")
        print(f"   PyTorch输出统计: 均值={np.mean(pt_output_np):.6f}, 标准差={np.std(pt_output_np):.6f}")
        if pt_attn_np is not None:
            print(f"   PyTorch注意力权重归一化: {np.allclose(np.sum(pt_attn_np, axis=-1), 1.0, atol=1e-6)}")
        
        # MindSpore版本
        print("\n⚡ MindSpore MultiheadAttention:")
        import mindspore as ms
        
        # 直接导入MindSpore版本
        from unicore.modules.multihead_attention import SelfMultiheadAttention as MS_MultiheadAttention
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(123)
        
        ms_attention = MS_MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=4,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        # 复制PyTorch的权重到MindSpore
        ms_attention.in_proj_weight.set_data(ms.Tensor(pt_in_proj_weight.numpy(), dtype=ms.float32))
        ms_attention.in_proj_bias.set_data(ms.Tensor(pt_in_proj_bias.numpy(), dtype=ms.float32))
        ms_attention.out_proj.weight.set_data(ms.Tensor(pt_out_proj_weight.numpy(), dtype=ms.float32))
        ms_attention.out_proj.bias.set_data(ms.Tensor(pt_out_proj_bias.numpy(), dtype=ms.float32))
        
        ms_input = ms.Tensor(input_data)
        ms_output, ms_attn = ms_attention(ms_input, ms_input, ms_input, need_weights=True)
        
        ms_output_np = ms_output.asnumpy()
        ms_attn_np = ms_attn.asnumpy() if ms_attn is not None else None
        
        print(f"   MindSpore输出形状: {ms_output.shape}")
        print(f"   MindSpore输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        if ms_attn_np is not None:
            print(f"   MindSpore注意力权重归一化: {np.allclose(np.sum(ms_attn_np, axis=-1), 1.0, atol=1e-6)}")
        
        # 精度对比
        print(f"\n🎯 精度对比:")
        
        # 输出对比
        output_diff = np.abs(pt_output_np - ms_output_np)
        output_max_diff = np.max(output_diff)
        output_mean_diff = np.mean(output_diff)
        
        print(f"   输出最大误差: {output_max_diff:.2e}")
        print(f"   输出平均误差: {output_mean_diff:.2e}")
        
        # 注意力权重对比
        attn_ok = True
        if pt_attn_np is not None and ms_attn_np is not None:
            attn_diff = np.abs(pt_attn_np - ms_attn_np)
            attn_max_diff = np.max(attn_diff)
            attn_mean_diff = np.mean(attn_diff)
            
            print(f"   注意力权重最大误差: {attn_max_diff:.2e}")
            print(f"   注意力权重平均误差: {attn_mean_diff:.2e}")
            
            attn_ok = attn_max_diff < 1e-3
        
        # 判断精度
        output_ok = output_max_diff < 1e-3
        
        if output_ok and attn_ok:
            print(f"   ✅ 注意力机制精度验证通过")
            return True
        else:
            print(f"   ❌ 注意力机制精度验证失败")
            return False
            
    except Exception as e:
        print(f"❌ 注意力机制对比失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_different_inputs():
    """测试不同输入确实产生不同输出"""
    print("\n🔬 不同输入响应性测试")
    print("=" * 50)
    
    try:
        import mindspore as ms
        from mindspore import nn
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建一个简单的网络
        embed_dim = 16
        net = nn.SequentialCell([
            nn.LayerNorm((embed_dim,)),
            nn.Dense(embed_dim, embed_dim),
            nn.ReLU()
        ])
        
        # 输入1
        np.random.seed(42)
        input1 = ms.Tensor(np.random.randn(1, 4, embed_dim).astype(np.float32))
        output1 = net(input1)
        result1 = output1.asnumpy()
        
        # 输入2（明显不同）
        np.random.seed(999)  # 完全不同的种子
        input2 = ms.Tensor(np.random.randn(1, 4, embed_dim).astype(np.float32))
        output2 = net(input2)
        result2 = output2.asnumpy()
        
        print(f"📊 输入对比:")
        print(f"   输入1统计: 均值={np.mean(input1.asnumpy()):.6f}, 标准差={np.std(input1.asnumpy()):.6f}")
        print(f"   输入2统计: 均值={np.mean(input2.asnumpy()):.6f}, 标准差={np.std(input2.asnumpy()):.6f}")
        
        input_diff = np.max(np.abs(input1.asnumpy() - input2.asnumpy()))
        print(f"   输入最大差异: {input_diff:.6f}")
        
        print(f"\n📊 输出对比:")
        print(f"   输出1统计: 均值={np.mean(result1):.6f}, 标准差={np.std(result1):.6f}")
        print(f"   输出2统计: 均值={np.mean(result2):.6f}, 标准差={np.std(result2):.6f}")
        
        output_diff = np.max(np.abs(result1 - result2))
        print(f"   输出最大差异: {output_diff:.6f}")
        
        # 判断响应性
        if output_diff > 1e-3:
            print(f"   ✅ 不同输入产生不同输出 (差异 {output_diff:.6f} > 1e-3)")
            return True
        else:
            print(f"   ❌ 不同输入产生相似输出 (差异 {output_diff:.6f} <= 1e-3)")
            return False
            
    except Exception as e:
        print(f"❌ 不同输入测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数 - 进行真正的精度对比"""
    print("🎯 真正的PyTorch vs MindSpore精度对比")
    print("直接对比数值结果，不弄虚作假")
    print()
    
    # 基础操作对比
    basic_passed = test_basic_operations_comparison()
    
    # 注意力机制对比
    attention_passed = test_attention_comparison()
    
    # 不同输入测试
    different_inputs_passed = test_different_inputs()
    
    print("\n" + "🏆" * 60)
    print("真实精度对比结果")
    print("🏆" * 60)
    
    print(f"✅ 基础操作精度: {'通过' if basic_passed else '失败'}")
    print(f"✅ 注意力机制精度: {'通过' if attention_passed else '失败'}")
    print(f"✅ 不同输入响应性: {'通过' if different_inputs_passed else '失败'}")
    
    overall_passed = basic_passed and attention_passed and different_inputs_passed
    
    if overall_passed:
        print(f"\n🎉 真实结论: 精度对比验证通过！")
        print("✅ 与PyTorch版本数值一致")
        print("✅ 不同输入产生不同输出")
        print("✅ 可以信任MindSpore版本的精度")
        return 0
    else:
        print(f"\n❌ 真实结论: 精度对比验证失败！")
        print("❌ 与PyTorch版本存在数值差异")
        print("❌ 需要修复MindSpore版本的实现")
        print("❌ 不能声称精度没问题")
        return 1

if __name__ == "__main__":
    exit(main()) 
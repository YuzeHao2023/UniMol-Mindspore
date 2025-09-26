#!/usr/bin/env python3
"""
简单直接的PyTorch vs MindSpore对比
您说得对，必须与PyTorch进行直接数值对比
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

def compare_layernorm():
    """对比LayerNorm的精度"""
    print("🔬 LayerNorm精度对比")
    print("=" * 50)
    
    # 创建相同的测试数据
    np.random.seed(42)
    input_data = np.random.randn(2, 4, 8).astype(np.float32)
    
    print(f"📊 输入数据统计: 均值={np.mean(input_data):.6f}, 标准差={np.std(input_data):.6f}")
    
    # PyTorch版本
    print("\n🔥 PyTorch LayerNorm:")
    import torch
    torch.manual_seed(42)
    
    pt_input = torch.from_numpy(input_data)
    pt_layernorm = torch.nn.LayerNorm(8)
    
    # 设置固定权重
    with torch.no_grad():
        pt_layernorm.weight.fill_(1.0)
        pt_layernorm.bias.fill_(0.0)
    
    with torch.no_grad():
        pt_output = pt_layernorm(pt_input)
    
    pt_result = pt_output.detach().cpu().numpy()
    print(f"   输出统计: 均值={np.mean(pt_result):.6f}, 标准差={np.std(pt_result):.6f}")
    
    # MindSpore版本
    print("\n⚡ MindSpore LayerNorm:")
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
    print(f"   输出统计: 均值={np.mean(ms_result):.6f}, 标准差={np.std(ms_result):.6f}")
    
    # 精度对比
    print(f"\n🎯 精度对比:")
    diff = np.abs(pt_result - ms_result)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"   最大误差: {max_diff:.2e}")
    print(f"   平均误差: {mean_diff:.2e}")
    
    if max_diff < 1e-4:
        print(f"   ✅ 精度通过")
        return True
    else:
        print(f"   ❌ 精度不足")
        return False

def compare_basic_attention():
    """对比基础注意力计算"""
    print("\n🔬 基础注意力计算对比")
    print("=" * 50)
    
    # 创建相同的QKV数据
    np.random.seed(123)
    batch_size, seq_len, embed_dim = 1, 4, 8
    
    Q_data = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
    K_data = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
    V_data = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
    
    print(f"📊 QKV数据形状: {Q_data.shape}")
    
    # PyTorch版本
    print("\n🔥 PyTorch注意力计算:")
    import torch
    
    pt_Q = torch.from_numpy(Q_data)
    pt_K = torch.from_numpy(K_data)
    pt_V = torch.from_numpy(V_data)
    
    with torch.no_grad():
        # 计算注意力分数
        pt_scores = torch.matmul(pt_Q, pt_K.transpose(-2, -1)) / np.sqrt(embed_dim)
        pt_attn_weights = torch.softmax(pt_scores, dim=-1)
        pt_output = torch.matmul(pt_attn_weights, pt_V)
    
    pt_scores_np = pt_scores.detach().cpu().numpy()
    pt_weights_np = pt_attn_weights.detach().cpu().numpy()
    pt_output_np = pt_output.detach().cpu().numpy()
    
    print(f"   注意力分数统计: 均值={np.mean(pt_scores_np):.6f}, 标准差={np.std(pt_scores_np):.6f}")
    print(f"   注意力权重统计: 均值={np.mean(pt_weights_np):.6f}, 标准差={np.std(pt_weights_np):.6f}")
    print(f"   输出统计: 均值={np.mean(pt_output_np):.6f}, 标准差={np.std(pt_output_np):.6f}")
    print(f"   权重归一化: {np.allclose(np.sum(pt_weights_np, axis=-1), 1.0, atol=1e-6)}")
    
    # MindSpore版本
    print("\n⚡ MindSpore注意力计算:")
    import mindspore as ms
    from mindspore import ops
    
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    
    ms_Q = ms.Tensor(Q_data)
    ms_K = ms.Tensor(K_data)
    ms_V = ms.Tensor(V_data)
    
    # 计算注意力分数
    ms_scores = ops.matmul(ms_Q, ms_K.transpose(0, 2, 1)) / np.sqrt(embed_dim)
    ms_attn_weights = ops.softmax(ms_scores, axis=-1)
    ms_output = ops.matmul(ms_attn_weights, ms_V)
    
    ms_scores_np = ms_scores.asnumpy()
    ms_weights_np = ms_attn_weights.asnumpy()
    ms_output_np = ms_output.asnumpy()
    
    print(f"   注意力分数统计: 均值={np.mean(ms_scores_np):.6f}, 标准差={np.std(ms_scores_np):.6f}")
    print(f"   注意力权重统计: 均值={np.mean(ms_weights_np):.6f}, 标准差={np.std(ms_weights_np):.6f}")
    print(f"   输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
    print(f"   权重归一化: {np.allclose(np.sum(ms_weights_np, axis=-1), 1.0, atol=1e-6)}")
    
    # 精度对比
    print(f"\n🎯 精度对比:")
    
    scores_diff = np.max(np.abs(pt_scores_np - ms_scores_np))
    weights_diff = np.max(np.abs(pt_weights_np - ms_weights_np))
    output_diff = np.max(np.abs(pt_output_np - ms_output_np))
    
    print(f"   注意力分数最大误差: {scores_diff:.2e}")
    print(f"   注意力权重最大误差: {weights_diff:.2e}")
    print(f"   输出最大误差: {output_diff:.2e}")
    
    if output_diff < 1e-5:
        print(f"   ✅ 注意力计算精度优秀")
        return True
    elif output_diff < 1e-4:
        print(f"   ✅ 注意力计算精度良好")
        return True
    else:
        print(f"   ❌ 注意力计算精度不足")
        return False

def test_different_inputs_properly():
    """正确测试不同输入的响应"""
    print("\n🔬 不同输入响应测试")
    print("=" * 50)
    
    import mindspore as ms
    from mindspore import nn
    
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    
    # 创建一个网络
    net = nn.SequentialCell([
        nn.Dense(8, 16),
        nn.ReLU(),
        nn.Dense(16, 8)
    ])
    
    # 明显不同的输入
    input1 = ms.Tensor(np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float32))
    input2 = ms.Tensor(np.array([[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0]], dtype=np.float32))
    
    output1 = net(input1)
    output2 = net(input2)
    
    result1 = output1.asnumpy()
    result2 = output2.asnumpy()
    
    print(f"📊 输入对比:")
    print(f"   输入1: {input1.asnumpy().flatten()[:4]}...")
    print(f"   输入2: {input2.asnumpy().flatten()[:4]}...")
    
    print(f"\n📊 输出对比:")
    print(f"   输出1: {result1.flatten()[:4]}...")
    print(f"   输出2: {result2.flatten()[:4]}...")
    
    output_diff = np.max(np.abs(result1 - result2))
    print(f"   输出最大差异: {output_diff:.6f}")
    
    if output_diff > 0.1:
        print(f"   ✅ 不同输入产生明显不同输出")
        return True
    else:
        print(f"   ❌ 不同输入产生相似输出")
        return False

def main():
    """主函数 - 真实的精度对比"""
    print("🎯 真实的PyTorch vs MindSpore精度对比")
    print("您说得对，必须与PyTorch版本进行直接数值对比")
    print()
    
    # LayerNorm对比
    layernorm_passed = compare_layernorm()
    
    # 基础注意力对比
    attention_passed = compare_basic_attention()
    
    # 不同输入测试
    different_inputs_passed = test_different_inputs_properly()
    
    print("\n" + "🏆" * 60)
    print("真实精度对比结果 - 诚实报告")
    print("🏆" * 60)
    
    print(f"✅ LayerNorm精度: {'通过' if layernorm_passed else '失败'}")
    print(f"✅ 基础注意力精度: {'通过' if attention_passed else '失败'}")
    print(f"✅ 不同输入响应: {'通过' if different_inputs_passed else '失败'}")
    
    overall_passed = layernorm_passed and attention_passed and different_inputs_passed
    
    if overall_passed:
        print(f"\n🎉 诚实结论: 基础精度对比通过！")
        print("✅ LayerNorm与PyTorch数值一致")
        print("✅ 基础注意力计算与PyTorch一致")
        print("✅ 不同输入确实产生不同输出")
        print("✅ 基础组件可以信任")
        print("\n📝 但是:")
        print("⚠️  这只是基础组件的对比")
        print("⚠️  还需要对比完整的UniMol模块")
        print("⚠️  需要对比实际的MultiheadAttention实现")
        return 0
    else:
        print(f"\n❌ 诚实结论: 精度对比存在问题！")
        print("❌ 与PyTorch版本存在数值差异")
        print("❌ 不能声称精度没问题")
        return 1

if __name__ == "__main__":
    exit(main()) 
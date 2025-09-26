#!/usr/bin/env python3
"""
UniMol模块精度对比测试
直接使用pytorch_unimol和unimol目录中的实际模块进行对比
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))
sys.path.insert(0, str(project_root / "unimol"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "unicore"))

def compare_tensors_simple(pt_tensor, ms_tensor, name="tensor", tolerance=1e-4):
    """简单的张量精度对比"""
    # 转换为numpy
    if hasattr(pt_tensor, 'detach'):
        pt_np = pt_tensor.detach().cpu().numpy()
    else:
        pt_np = np.array(pt_tensor)
    
    if hasattr(ms_tensor, 'asnumpy'):
        ms_np = ms_tensor.asnumpy()
    else:
        ms_np = np.array(ms_tensor)
    
    # 形状检查
    if pt_np.shape != ms_np.shape:
        print(f"❌ {name}形状不匹配: PyTorch={pt_np.shape}, MindSpore={ms_np.shape}")
        return False
    
    # 数值比较
    diff = np.abs(pt_np - ms_np)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    print(f"📊 {name}:")
    print(f"   最大误差: {max_diff:.2e}")
    print(f"   平均误差: {mean_diff:.2e}")
    print(f"   形状: {pt_np.shape}")
    
    if max_diff < tolerance:
        print(f"   ✅ 精度通过")
        return True
    else:
        print(f"   ❌ 精度不足 (阈值: {tolerance:.2e})")
        return False

def test_unimol_multihead_attention():
    """测试UniMol的MultiheadAttention模块"""
    print("🧪 测试UniMol MultiheadAttention模块")
    print("=" * 60)
    
    try:
        # 导入PyTorch版本
        print("导入PyTorch版本...")
        import torch
        torch.manual_seed(42)
        
        # 这里需要小心处理导入，避免冲突
        import importlib.util
        
        # 动态导入PyTorch版本的MultiheadAttention
        pt_mha_path = project_root / "pytorch_unimol" / "unicore" / "modules" / "multihead_attention.py"
        spec = importlib.util.spec_from_file_location("pt_multihead_attention", pt_mha_path)
        pt_mha_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pt_mha_module)
        
        # 创建PyTorch版本
        embed_dim = 32
        num_heads = 4
        seq_len = 6
        batch_size = 2
        
        pt_attention = pt_mha_module.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        # 创建测试数据 (seq_len, batch_size, embed_dim) - UniMol格式
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        
        print(f"✅ PyTorch MultiheadAttention创建成功")
        print(f"   输入形状: {pt_input.shape}")
        
        # PyTorch前向传播
        with torch.no_grad():
            pt_output, pt_attn = pt_attention(pt_input, pt_input, pt_input, need_weights=True)
        
        print(f"   PyTorch输出形状: {pt_output.shape}")
        if pt_attn is not None:
            print(f"   PyTorch注意力权重形状: {pt_attn.shape}")
        
        # 导入MindSpore版本
        print("\n导入MindSpore版本...")
        import mindspore as ms
        from unicore.modules.multihead_attention import MultiheadAttention as MS_MultiheadAttention
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建MindSpore版本
        ms_attention = MS_MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.0,
            bias=True,
            self_attention=True
        )
        
        print(f"✅ MindSpore MultiheadAttention创建成功")
        
        # 复制权重从PyTorch到MindSpore
        print("🔄 复制权重...")
        
        # 获取PyTorch权重
        pt_in_proj_weight = pt_attention.in_proj_weight.detach().cpu().numpy()
        pt_in_proj_bias = pt_attention.in_proj_bias.detach().cpu().numpy()
        pt_out_proj_weight = pt_attention.out_proj.weight.detach().cpu().numpy()
        pt_out_proj_bias = pt_attention.out_proj.bias.detach().cpu().numpy()
        
        # 设置MindSpore权重
        ms_attention.in_proj_weight.set_data(ms.Tensor(pt_in_proj_weight, dtype=ms.float32))
        ms_attention.in_proj_bias.set_data(ms.Tensor(pt_in_proj_bias, dtype=ms.float32))
        ms_attention.out_proj.weight.set_data(ms.Tensor(pt_out_proj_weight, dtype=ms.float32))
        ms_attention.out_proj.bias.set_data(ms.Tensor(pt_out_proj_bias, dtype=ms.float32))
        
        print("✅ 权重复制完成")
        
        # MindSpore前向传播
        ms_input = ms.Tensor(input_data)
        ms_output, ms_attn = ms_attention(ms_input, ms_input, ms_input, need_weights=True)
        
        print(f"   MindSpore输出形状: {ms_output.shape}")
        if ms_attn is not None:
            print(f"   MindSpore注意力权重形状: {ms_attn.shape}")
        
        # 精度对比
        print(f"\n🔍 精度对比:")
        output_ok = compare_tensors_simple(pt_output, ms_output, "MultiheadAttention输出")
        
        attn_ok = True
        if pt_attn is not None and ms_attn is not None:
            attn_ok = compare_tensors_simple(pt_attn, ms_attn, "注意力权重")
        
        return output_ok and attn_ok
        
    except Exception as e:
        print(f"❌ UniMol MultiheadAttention测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_unimol_transformer_encoder_layer():
    """测试UniMol的TransformerEncoderLayer"""
    print("\n🧪 测试UniMol TransformerEncoderLayer模块")
    print("=" * 60)
    
    try:
        # 导入PyTorch版本
        import torch
        torch.manual_seed(42)
        
        # 动态导入避免冲突
        import importlib.util
        
        pt_tel_path = project_root / "pytorch_unimol" / "unicore" / "modules" / "transformer_encoder_layer.py"
        spec = importlib.util.spec_from_file_location("pt_transformer_encoder_layer", pt_tel_path)
        pt_tel_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pt_tel_module)
        
        # 创建PyTorch版本
        embed_dim = 32
        ffn_dim = 128
        num_heads = 4
        
        pt_layer = pt_tel_module.TransformerEncoderLayer(
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_dim,
            attention_heads=num_heads,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0
        )
        
        # 测试数据
        seq_len = 6
        batch_size = 2
        input_data = np.random.randn(seq_len, batch_size, embed_dim).astype(np.float32)
        pt_input = torch.from_numpy(input_data)
        
        print(f"✅ PyTorch TransformerEncoderLayer创建成功")
        
        # PyTorch前向传播
        with torch.no_grad():
            pt_output = pt_layer(pt_input)
        
        print(f"   PyTorch输出形状: {pt_output.shape}")
        
        # 导入MindSpore版本
        import mindspore as ms
        from unicore.modules.transformer_encoder_layer import TransformerEncoderLayer as MS_TransformerEncoderLayer
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建MindSpore版本
        ms_layer = MS_TransformerEncoderLayer(
            embed_dim=embed_dim,
            ffn_embed_dim=ffn_dim,
            attention_heads=num_heads,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0
        )
        
        print(f"✅ MindSpore TransformerEncoderLayer创建成功")
        
        # 复制权重 (这里需要复制所有子模块的权重)
        print("🔄 复制权重...")
        
        # 复制self_attn权重
        ms_layer.self_attn.in_proj_weight.set_data(ms.Tensor(pt_layer.self_attn.in_proj_weight.detach().cpu().numpy()))
        ms_layer.self_attn.in_proj_bias.set_data(ms.Tensor(pt_layer.self_attn.in_proj_bias.detach().cpu().numpy()))
        ms_layer.self_attn.out_proj.weight.set_data(ms.Tensor(pt_layer.self_attn.out_proj.weight.detach().cpu().numpy()))
        ms_layer.self_attn.out_proj.bias.set_data(ms.Tensor(pt_layer.self_attn.out_proj.bias.detach().cpu().numpy()))
        
        # 复制LayerNorm权重
        ms_layer.self_attn_layer_norm.gamma.set_data(ms.Tensor(pt_layer.self_attn_layer_norm.weight.detach().cpu().numpy()))
        ms_layer.self_attn_layer_norm.beta.set_data(ms.Tensor(pt_layer.self_attn_layer_norm.bias.detach().cpu().numpy()))
        
        # 复制FFN权重
        ms_layer.fc1.weight.set_data(ms.Tensor(pt_layer.fc1.weight.detach().cpu().numpy()))
        ms_layer.fc1.bias.set_data(ms.Tensor(pt_layer.fc1.bias.detach().cpu().numpy()))
        ms_layer.fc2.weight.set_data(ms.Tensor(pt_layer.fc2.weight.detach().cpu().numpy()))
        ms_layer.fc2.bias.set_data(ms.Tensor(pt_layer.fc2.bias.detach().cpu().numpy()))
        
        # 复制final LayerNorm权重
        ms_layer.final_layer_norm.gamma.set_data(ms.Tensor(pt_layer.final_layer_norm.weight.detach().cpu().numpy()))
        ms_layer.final_layer_norm.beta.set_data(ms.Tensor(pt_layer.final_layer_norm.bias.detach().cpu().numpy()))
        
        print("✅ 权重复制完成")
        
        # MindSpore前向传播
        ms_input = ms.Tensor(input_data)
        ms_output = ms_layer(ms_input)
        
        print(f"   MindSpore输出形状: {ms_output.shape}")
        
        # 精度对比
        print(f"\n🔍 精度对比:")
        output_ok = compare_tensors_simple(pt_output, ms_output, "TransformerEncoderLayer输出", tolerance=1e-3)
        
        return output_ok
        
    except Exception as e:
        print(f"❌ UniMol TransformerEncoderLayer测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("🎯 UniMol模块精度对比验证")
    print("直接使用pytorch_unimol和unimol目录中的实际模块")
    print()
    
    # 测试MultiheadAttention
    mha_passed = test_unimol_multihead_attention()
    
    # 测试TransformerEncoderLayer  
    tel_passed = test_unimol_transformer_encoder_layer()
    
    print("\n" + "🏆" * 60)
    print("UniMol模块精度验证总结")
    print("🏆" * 60)
    
    print(f"✅ MultiheadAttention: {'通过' if mha_passed else '失败'}")
    print(f"✅ TransformerEncoderLayer: {'通过' if tel_passed else '失败'}")
    
    overall_passed = mha_passed and tel_passed
    
    if overall_passed:
        print("\n🎉 结论: UniMol模块精度验证通过！")
        print("✅ PyTorch和MindSpore版本的UniMol模块输出一致")
        print("✅ 可以继续测试完整的UniMol模型")
        return 0
    else:
        print("\n⚠️  结论: 存在精度问题，需要修改MindSpore版本代码")
        print("❌ 请根据测试结果修复相应模块")
        return 1

if __name__ == "__main__":
    exit(main()) 
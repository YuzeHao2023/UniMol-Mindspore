#!/usr/bin/env python3
"""
简单的UniMol MindSpore模型测试脚本
用于验证基础功能是否正常
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# 添加项目路径到Python搜索路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))
print(f"添加路径: {project_root}")
print(f"添加路径: {project_root / 'unimol'}")

def test_basic_imports():
    """测试基础导入"""
    print("=== 测试基础导入 ===")
    
    try:
        import mindspore as ms
        print(f"✅ MindSpore导入成功，版本: {ms.__version__}")
        
        # 设置基础配置
        ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
        ms.set_seed(42)
        print("✅ MindSpore配置成功")
        
    except ImportError as e:
        print(f"❌ MindSpore导入失败: {e}")
        return False
    
    try:
        from unicore.data import Dictionary
        print("✅ Unicore数据模块导入成功")
    except ImportError as e:
        print(f"❌ Unicore导入失败: {e}")
        return False
        
    try:
        from unimol.models.unimol import UniMolModel, base_architecture
        print("✅ UniMol模型导入成功")
    except ImportError as e:
        print(f"❌ UniMol模型导入失败: {e}")
        return False
        
    return True

def test_model_creation():
    """测试模型创建"""
    print("\n=== 测试模型创建 ===")
    
    try:
        import mindspore as ms
        from unicore.data import Dictionary
        from unimol.models.unimol import UniMolModel, base_architecture
        
                 # 创建简单字典
         atom_dict = Dictionary()
         # 手动添加特殊符号
         atom_dict.add_symbol("[PAD]", is_special=True)
         atom_dict.add_symbol("[CLS]", is_special=True) 
         atom_dict.add_symbol("[SEP]", is_special=True)
         atom_dict.add_symbol("[UNK]", is_special=True)
         # 添加原子符号
         for i in range(1, 120):  # 原子序数1-119
             atom_dict.add_symbol(str(i))
         print(f"✅ 字典创建成功，大小: {len(atom_dict)}")
         print(f"   特殊符号索引: pad={atom_dict.pad()}, bos={atom_dict.bos()}, eos={atom_dict.eos()}, unk={atom_dict.unk()}")
        
        # 创建模型配置
        args = argparse.Namespace()
        args.encoder_layers = 2  # 很小的模型用于测试
        args.encoder_embed_dim = 64
        args.encoder_ffn_embed_dim = 256
        args.encoder_attention_heads = 4
        args.dropout = 0.1
        args.emb_dropout = 0.1
        args.attention_dropout = 0.1
        args.activation_dropout = 0.0
        args.max_seq_len = 64
        args.activation_fn = "gelu"
        args.mode = "infer"
        args.masked_token_loss = -1.0
        args.masked_coord_loss = -1.0
        args.masked_dist_loss = -1.0
        args.delta_pair_repr_norm_loss = -1.0
        base_architecture(args)
        print("✅ 模型配置创建成功")
        
        # 创建模型
        class MockTask:
            def __init__(self, dictionary):
                self.dictionary = dictionary
        
        task = MockTask(atom_dict)
        model = UniMolModel.build_model(args, task)
        model.set_train(False)
        print("✅ 模型创建成功")
        
        return model, args, atom_dict
        
    except Exception as e:
        print(f"❌ 模型创建失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_forward_pass(model, args, atom_dict):
    """测试前向传播"""
    print("\n=== 测试前向传播 ===")
    
    try:
        import mindspore as ms
        
        # 创建简单测试数据
        batch_size = 1
        seq_len = 5
        
        # 原子类型 (C, C, O, H, H)
        atoms = ms.Tensor([[6, 6, 8, 1, 1]], dtype=ms.int32)
        
        # 坐标
        coords = ms.Tensor([[[0.0, 0.0, 0.0],
                           [1.5, 0.0, 0.0],
                           [2.0, 1.4, 0.0],
                           [-0.5, -0.9, 0.0],
                           [1.9, -0.5, 0.9]]], dtype=ms.float32)
        
        # 距离和边类型（简单初始化）
        distance = ms.ops.zeros((batch_size, seq_len, seq_len), ms.float32)
        edge_type = ms.ops.zeros((batch_size, seq_len, seq_len), ms.int32)
        
        print(f"输入形状:")
        print(f"  atoms: {atoms.shape}")
        print(f"  coords: {coords.shape}")
        print(f"  distance: {distance.shape}")
        print(f"  edge_type: {edge_type.shape}")
        
        # 前向传播
        encoder_rep, encoder_pair_rep = model(
            src_tokens=atoms,
            src_distance=distance,
            src_coord=coords,
            src_edge_type=edge_type,
            features_only=True
        )
        
        print(f"✅ 前向传播成功")
        print(f"输出形状:")
        print(f"  encoder_rep: {encoder_rep.shape}")
        print(f"  encoder_pair_rep: {encoder_pair_rep.shape}")
        
        # 检查输出是否合理
        rep_mean = ms.ops.mean(encoder_rep).asnumpy()
        rep_std = ms.ops.std(encoder_rep).asnumpy()
        print(f"encoder_rep统计:")
        print(f"  均值: {rep_mean:.6f}")
        print(f"  标准差: {rep_std:.6f}")
        
        return True
        
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🚀 开始UniMol MindSpore基础测试")
    
    # 测试导入
    if not test_basic_imports():
        print("❌ 基础导入测试失败，退出")
        return
    
    # 测试模型创建
    model, args, atom_dict = test_model_creation()
    if model is None:
        print("❌ 模型创建测试失败，退出")
        return
    
    # 测试前向传播
    if not test_forward_pass(model, args, atom_dict):
        print("❌ 前向传播测试失败，退出")
        return
    
    print("\n🎉 所有基础测试通过！")
    print("\n📋 测试总结:")
    print("  ✅ MindSpore环境配置正常")
    print("  ✅ 模块导入成功")
    print("  ✅ 模型创建成功")
    print("  ✅ 前向传播正常")
    print("\n下一步建议:")
    print("  1. 运行更复杂的精度对齐测试")
    print("  2. 测试训练流程")
    print("  3. 验证与PyTorch版本的一致性")

if __name__ == "__main__":
    main() 
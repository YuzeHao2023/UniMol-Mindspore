#!/usr/bin/env python3
"""
UniMol MindSpore基础测试脚本
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))

def main():
    print("🚀 UniMol MindSpore基础测试")
    
    # 导入测试
    try:
        import mindspore as ms
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        print("✅ MindSpore配置成功")
        
        from unicore.data import Dictionary
        from unimol.models.unimol import UniMolModel, base_architecture
        print("✅ 模块导入成功")
        
        # 创建字典
        atom_dict = Dictionary()
        atom_dict.add_symbol("[PAD]", is_special=True)
        atom_dict.add_symbol("[CLS]", is_special=True) 
        atom_dict.add_symbol("[SEP]", is_special=True)
        atom_dict.add_symbol("[UNK]", is_special=True)
        for i in range(1, 120):
            atom_dict.add_symbol(str(i))
        print(f"✅ 字典创建成功，大小: {len(atom_dict)}")
        
        # 创建模型
        args = argparse.Namespace()
        args.encoder_layers = 2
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
        
        class MockTask:
            def __init__(self, dictionary):
                self.dictionary = dictionary
        
        task = MockTask(atom_dict)
        model = UniMolModel.build_model(args, task)
        model.set_train(False)
        print("✅ 模型创建成功")
        
        # 测试前向传播
        atoms = ms.Tensor([[6, 6, 8, 1, 1]], dtype=ms.int32)
        coords = ms.Tensor([[[0.0, 0.0, 0.0],
                           [1.5, 0.0, 0.0],
                           [2.0, 1.4, 0.0],
                           [-0.5, -0.9, 0.0],
                                                        [1.9, -0.5, 0.9]]], dtype=ms.float32)
         
         import mindspore.mint as mint
         distance = mint.zeros((1, 5, 5), dtype=ms.float32)
         edge_type = mint.zeros((1, 5, 5), dtype=ms.int32)
        
        encoder_rep, encoder_pair_rep = model(
            src_tokens=atoms,
            src_distance=distance,
            src_coord=coords,
            src_edge_type=edge_type,
            features_only=True
        )
        
        print("✅ 前向传播成功")
        print(f"输出形状: encoder_rep={encoder_rep.shape}, encoder_pair_rep={encoder_pair_rep.shape}")
        print("🎉 所有测试通过！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 
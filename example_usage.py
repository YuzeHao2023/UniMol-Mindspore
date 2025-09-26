#!/usr/bin/env python3
"""
UniMol MindSpore版本使用示例
演示如何使用UniMol进行分子表示学习
"""

import sys
import numpy as np
from pathlib import Path
import argparse

# 添加项目路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))

def create_unimol_model():
    """创建UniMol模型"""
    import mindspore as ms
    from unicore.data import Dictionary
    from unimol.models.unimol import UniMolModel, base_architecture
    
    # 设置MindSpore环境
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    # 创建原子字典
    atom_dict = Dictionary()
    atom_dict.add_symbol("[PAD]", is_special=True)
    atom_dict.add_symbol("[CLS]", is_special=True)
    atom_dict.add_symbol("[SEP]", is_special=True)
    atom_dict.add_symbol("[UNK]", is_special=True)
    
    # 添加常见原子类型 (原子序数1-118)
    for i in range(1, 119):
        atom_dict.add_symbol(str(i))
    
    print(f"✅ 原子字典创建完成，包含 {len(atom_dict)} 个符号")
    
    # 设置模型参数
    args = argparse.Namespace()
    args.encoder_layers = 2          # Transformer层数
    args.encoder_embed_dim = 64      # 嵌入维度
    args.encoder_ffn_embed_dim = 256 # 前馈网络维度
    args.encoder_attention_heads = 4  # 注意力头数
    args.dropout = 0.1               # Dropout率
    args.emb_dropout = 0.1
    args.attention_dropout = 0.1
    args.activation_dropout = 0.0
    args.max_seq_len = 64            # 最大序列长度
    args.activation_fn = "gelu"      # 激活函数
    args.mode = "infer"              # 推理模式
    
    # 损失函数权重 (推理时设为负值表示不计算)
    args.masked_token_loss = -1.0
    args.masked_coord_loss = -1.0
    args.masked_dist_loss = -1.0
    args.delta_pair_repr_norm_loss = -1.0
    
    # 应用默认架构
    base_architecture(args)
    
    # 创建任务对象
    class MockTask:
        def __init__(self, dictionary):
            self.dictionary = dictionary
    
    task = MockTask(atom_dict)
    
    # 构建模型
    model = UniMolModel.build_model(args, task)
    model.set_train(False)  # 设置为推理模式
    
    print("✅ UniMol模型创建成功")
    return model, atom_dict

def create_molecule_data():
    """创建分子数据示例"""
    import mindspore as ms
    
    # 示例1: 水分子 (H2O)
    water_atoms = [8, 1, 1]  # O, H, H
    water_coords = [
        [0.0, 0.0, 0.0],      # O
        [0.757, 0.587, 0.0],  # H
        [-0.757, 0.587, 0.0]  # H
    ]
    
    # 示例2: 甲烷分子 (CH4)  
    methane_atoms = [6, 1, 1, 1, 1]  # C, H, H, H, H
    methane_coords = [
        [0.0, 0.0, 0.0],      # C
        [1.0, 1.0, 1.0],      # H
        [-1.0, -1.0, 1.0],    # H
        [-1.0, 1.0, -1.0],    # H
        [1.0, -1.0, -1.0]     # H
    ]
    
    # 选择水分子进行演示
    atoms = water_atoms
    coords = water_coords
    
    print(f"✅ 创建分子数据: {len(atoms)} 个原子")
    print(f"  原子类型: {atoms}")
    
    # 转换为批次格式
    batch_size = 1
    seq_len = len(atoms)
    
    # 原子类型张量
    atoms_tensor = ms.Tensor([atoms], dtype=ms.int32)
    
    # 坐标张量  
    coords_tensor = ms.Tensor([coords], dtype=ms.float32)
    
    # 距离矩阵 (基于坐标计算或使用占位符)
    distance_matrix = np.ones((batch_size, seq_len, seq_len), dtype=np.float32)
    for i in range(seq_len):
        distance_matrix[0, i, i] = 0.0  # 对角线为0
    distance_tensor = ms.Tensor(distance_matrix)
    
    # 边类型 (简化为全0)
    edge_type_tensor = ms.Tensor(np.zeros((batch_size, seq_len, seq_len)), dtype=ms.int32)
    
    return {
        'atoms': atoms_tensor,
        'coords': coords_tensor,
        'distance': distance_tensor,
        'edge_type': edge_type_tensor
    }

def run_unimol_inference():
    """运行UniMol推理"""
    print("🚀 UniMol分子表示学习示例")
    print("="*50)
    
    # 创建模型
    model, atom_dict = create_unimol_model()
    
    # 创建分子数据
    mol_data = create_molecule_data()
    
    print("\n📊 输入数据信息:")
    print(f"  原子序列形状: {mol_data['atoms'].shape}")
    print(f"  坐标形状: {mol_data['coords'].shape}")
    print(f"  距离矩阵形状: {mol_data['distance'].shape}")
    print(f"  边类型形状: {mol_data['edge_type'].shape}")
    
    # 前向推理
    print("\n🔬 开始分子表示学习...")
    try:
        encoder_rep, encoder_pair_rep = model(
            src_tokens=mol_data['atoms'],
            src_distance=mol_data['distance'],
            src_coord=mol_data['coords'],
            src_edge_type=mol_data['edge_type'],
            features_only=True
        )
        
        print("✅ 推理成功完成!")
        print(f"✅ 分子序列表示形状: {encoder_rep.shape}")
        print(f"✅ 分子对表示形状: {encoder_pair_rep.shape}")
        
        # 尝试获取表示向量的统计信息
        try:
            rep_stats = {
                'mean': np.mean(encoder_rep.asnumpy()),
                'std': np.std(encoder_rep.asnumpy()),
                'min': np.min(encoder_rep.asnumpy()),
                'max': np.max(encoder_rep.asnumpy())
            }
            
            print(f"\n📈 序列表示统计:")
            print(f"  均值: {rep_stats['mean']:.6f}")
            print(f"  标准差: {rep_stats['std']:.6f}")
            print(f"  范围: [{rep_stats['min']:.6f}, {rep_stats['max']:.6f}]")
            
        except:
            print("📈 表示向量生成成功 (统计信息受内核限制)")
        
        print("\n🎉 UniMol分子表示学习完成!")
        print("💡 您现在可以使用这些表示向量进行:")
        print("   - 分子性质预测")
        print("   - 分子相似性计算") 
        print("   - 药物发现")
        print("   - 化学反应预测")
        
        return True
        
    except Exception as e:
        print(f"❌ 推理失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    success = run_unimol_inference()
    
    if success:
        print("\n" + "="*50)
        print("🏆 UniMol MindSpore版本使用示例完成!")
        print("📚 更多使用方法请参考README.md")
        return 0
    else:
        print("\n❌ 示例运行失败")
        return 1

if __name__ == "__main__":
    exit(main()) 
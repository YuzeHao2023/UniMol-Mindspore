#!/usr/bin/env python3
"""
模型创建和权重复制工具函数
解决PyTorch和MindSpore模型注册冲突问题
"""

import sys
import os
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import warnings
import argparse
warnings.filterwarnings('ignore')

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))

def create_isolated_pytorch_model():
    """
    创建隔离的PyTorch模型，避免注册冲突
    """
    try:
        # 清除已注册的模型
        import importlib
        
        # 动态导入PyTorch版本
        pytorch_path = project_root / "pytorch_unimol" / "unimol"
        sys.path.insert(0, str(pytorch_path))
        
        import torch
        from pytorch_unimol.unimol.unimol.models.unimol import UniMolModel, base_architecture
        from pytorch_unimol.unicore.data import Dictionary
        
        # 设置随机种子
        torch.manual_seed(42)
        
        # 创建字典
        atom_dict = Dictionary()
        atom_dict.add_symbol("[PAD]", is_special=True)
        atom_dict.add_symbol("[CLS]", is_special=True)
        atom_dict.add_symbol("[SEP]", is_special=True)
        atom_dict.add_symbol("[UNK]", is_special=True)
        for i in range(1, 20):
            atom_dict.add_symbol(str(i))
        
        # 创建参数
        args = argparse.Namespace()
        args.encoder_layers = 1
        args.encoder_embed_dim = 32
        args.encoder_ffn_embed_dim = 128
        args.encoder_attention_heads = 4
        args.dropout = 0.0
        args.emb_dropout = 0.0
        args.attention_dropout = 0.0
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
        model.eval()
        
        return model, atom_dict, args
        
    except Exception as e:
        print(f"❌ PyTorch模型创建失败: {e}")
        return None, None, None

def create_mindspore_model():
    """
    创建MindSpore模型
    """
    try:
        import mindspore as ms
        from unicore.data import Dictionary
        from unimol.models.unimol import UniMolModel, base_architecture
        
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        # 创建字典
        atom_dict = Dictionary()
        atom_dict.add_symbol("[PAD]", is_special=True)
        atom_dict.add_symbol("[CLS]", is_special=True)
        atom_dict.add_symbol("[SEP]", is_special=True)
        atom_dict.add_symbol("[UNK]", is_special=True)
        for i in range(1, 20):
            atom_dict.add_symbol(str(i))
        
        # 创建参数
        args = argparse.Namespace()
        args.encoder_layers = 1
        args.encoder_embed_dim = 32
        args.encoder_ffn_embed_dim = 128
        args.encoder_attention_heads = 4
        args.dropout = 0.0
        args.emb_dropout = 0.0
        args.attention_dropout = 0.0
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
        
        return model, atom_dict, args
        
    except Exception as e:
        print(f"❌ MindSpore模型创建失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def copy_weights_pytorch_to_mindspore(pt_model, ms_model) -> bool:
    """
    将PyTorch模型的权重复制到MindSpore模型
    
    Args:
        pt_model: PyTorch模型
        ms_model: MindSpore模型
    
    Returns:
        是否成功复制权重
    """
    try:
        import torch
        import mindspore as ms
        
        # 获取PyTorch模型的状态字典
        pt_state_dict = pt_model.state_dict()
        
        # 获取MindSpore模型的参数字典
        ms_param_dict = {param.name: param for param in ms_model.get_parameters()}
        
        copied_count = 0
        total_count = len(pt_state_dict)
        
        print(f"🔄 开始权重复制...")
        print(f"  PyTorch参数数量: {total_count}")
        print(f"  MindSpore参数数量: {len(ms_param_dict)}")
        
        for pt_name, pt_param in pt_state_dict.items():
            # 转换参数名称（处理可能的命名差异）
            ms_name = convert_param_name_pt_to_ms(pt_name)
            
            if ms_name in ms_param_dict:
                try:
                    # 转换PyTorch参数为numpy
                    pt_numpy = pt_param.detach().cpu().numpy()
                    
                    # 检查形状是否匹配
                    ms_param = ms_param_dict[ms_name]
                    if pt_numpy.shape != ms_param.shape:
                        print(f"⚠️  形状不匹配 {pt_name} -> {ms_name}: {pt_numpy.shape} vs {ms_param.shape}")
                        continue
                    
                    # 复制权重
                    ms_param.set_data(ms.Tensor(pt_numpy, dtype=ms_param.dtype))
                    copied_count += 1
                    
                except Exception as e:
                    print(f"❌ 复制参数失败 {pt_name} -> {ms_name}: {e}")
                    continue
            else:
                print(f"⚠️  找不到对应参数: {pt_name} -> {ms_name}")
        
        print(f"✅ 权重复制完成: {copied_count}/{total_count}")
        return copied_count > 0
        
    except Exception as e:
        print(f"❌ 权重复制失败: {e}")
        return False

def convert_param_name_pt_to_ms(pt_name: str) -> str:
    """
    转换PyTorch参数名称到MindSpore参数名称
    
    Args:
        pt_name: PyTorch参数名称
    
    Returns:
        MindSpore参数名称
    """
    # 处理常见的命名差异
    ms_name = pt_name
    
    # Embedding权重
    if '.weight' in ms_name and 'embed' in ms_name:
        ms_name = ms_name.replace('.weight', '.embedding_table')
    
    # 其他可能的命名转换
    # 这里可以根据具体情况添加更多转换规则
    
    return ms_name

def create_test_input_data(batch_size: int = 2, seq_len: int = 4, seed: int = 42) -> Dict[str, np.ndarray]:
    """
    创建测试输入数据
    
    Args:
        batch_size: 批大小
        seq_len: 序列长度
        seed: 随机种子
    
    Returns:
        包含测试数据的字典
    """
    np.random.seed(seed)
    
    # 原子类型（避免padding token 0）
    atoms = np.random.randint(1, 10, (batch_size, seq_len)).astype(np.int32)
    
    # 坐标
    coords = np.random.normal(0, 1, (batch_size, seq_len, 3)).astype(np.float32)
    
    # 距离矩阵
    distance = np.random.uniform(1, 5, (batch_size, seq_len, seq_len)).astype(np.float32)
    
    # 确保距离矩阵对称且对角线为0
    for b in range(batch_size):
        for i in range(seq_len):
            distance[b, i, i] = 0.0
            for j in range(i+1, seq_len):
                distance[b, j, i] = distance[b, i, j]
    
    # 边类型
    edge_type = np.random.randint(0, 100, (batch_size, seq_len, seq_len)).astype(np.int32)
    
    return {
        'atoms': atoms,
        'coords': coords,
        'distance': distance,
        'edge_type': edge_type
    }

def convert_data_to_pytorch(data: Dict[str, np.ndarray]):
    """将numpy数据转换为PyTorch张量"""
    try:
        import torch
        return {key: torch.from_numpy(value) for key, value in data.items()}
    except ImportError:
        raise ImportError("PyTorch未安装")

def convert_data_to_mindspore(data: Dict[str, np.ndarray]):
    """将numpy数据转换为MindSpore张量"""
    try:
        import mindspore as ms
        return {key: ms.Tensor(value) for key, value in data.items()}
    except ImportError:
        raise ImportError("MindSpore未安装")

def run_pytorch_model(model, data: Dict[str, np.ndarray]):
    """运行PyTorch模型"""
    try:
        import torch
        
        pt_data = convert_data_to_pytorch(data)
        
        with torch.no_grad():
            encoder_rep, encoder_pair_rep = model(
                src_tokens=pt_data['atoms'],
                src_distance=pt_data['distance'],
                src_coord=pt_data['coords'],
                src_edge_type=pt_data['edge_type'],
                features_only=True
            )
        
        return encoder_rep, encoder_pair_rep
        
    except Exception as e:
        print(f"❌ PyTorch模型运行失败: {e}")
        return None, None

def run_mindspore_model(model, data: Dict[str, np.ndarray]):
    """运行MindSpore模型"""
    try:
        import mindspore as ms
        
        ms_data = convert_data_to_mindspore(data)
        
        encoder_rep, encoder_pair_rep = model(
            src_tokens=ms_data['atoms'],
            src_distance=ms_data['distance'],
            src_coord=ms_data['coords'],
            src_edge_type=ms_data['edge_type'],
            features_only=True
        )
        
        return encoder_rep, encoder_pair_rep
        
    except Exception as e:
        print(f"❌ MindSpore模型运行失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def get_model_layer_by_name(model, layer_name: str):
    """
    根据名称获取模型中的特定层
    
    Args:
        model: 模型对象
        layer_name: 层名称
    
    Returns:
        对应的层对象
    """
    parts = layer_name.split('.')
    current = model
    
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        else:
            raise AttributeError(f"模型中找不到层: {layer_name}")
    
    return current 
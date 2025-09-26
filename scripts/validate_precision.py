#!/usr/bin/env python3
"""
UniMol精度验证脚本
用于验证MindSpore版本与PyTorch版本的精度对齐情况
"""

import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "unimol"))

def setup_mindspore():
    """设置MindSpore环境"""
    try:
        import mindspore as ms
        ms.set_context(
            mode=ms.GRAPH_MODE,
            device_target="CPU",  # 默认CPU，可改为Ascend
            device_id=0
        )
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
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("✅ PyTorch环境设置成功")
        return True
    except ImportError:
        print("❌ PyTorch未安装")
        return False

def create_test_data():
    """创建测试数据"""
    # 简单的分子数据用于测试
    test_data = {
        "atoms": [6, 6, 8, 1, 1, 1, 1],  # C-C-O-H-H-H-H (乙醇)
        "coordinates": [
            [0.0, 0.0, 0.0],      # C
            [1.5, 0.0, 0.0],      # C
            [2.0, 1.4, 0.0],      # O
            [-0.5, -0.9, 0.0],    # H
            [-0.5, 0.5, 0.9],     # H
            [-0.5, 0.5, -0.9],    # H
            [1.9, -0.5, 0.9],     # H
        ],
        "smi": "CCO"
    }
    
    # 转换为numpy数组
    test_data["atoms"] = np.array(test_data["atoms"], dtype=np.float32)
    test_data["coordinates"] = np.array(test_data["coordinates"], dtype=np.float32)
    
    return test_data

def test_mindspore_model(test_data):
    """测试MindSpore模型"""
    try:
        import mindspore as ms
        from unicore.data import Dictionary
        from unimol.models.unimol import UniMolModel, base_architecture
        from unimol.data.add_2d_conformer_dataset import Add2DConformerDataset
        
        print("\n=== 测试MindSpore模型 ===")
        
        # 创建字典
        dictionary_path = project_root / "unimol" / "example_data" / "molecule" / "dict.txt"
        if not dictionary_path.exists():
            # 创建简单字典用于测试
            atom_dict = Dictionary()
            for i in range(1, 120):  # 原子序数1-119
                atom_dict.add_symbol(str(i))
            atom_dict.finalize()
        else:
            atom_dict = Dictionary.load(str(dictionary_path))
        
        print(f"字典大小: {len(atom_dict)}")
        
        # 创建模型配置
        args = argparse.Namespace()
        args.encoder_layers = 3  # 减少层数用于快速测试
        args.encoder_embed_dim = 128
        args.encoder_ffn_embed_dim = 512
        args.encoder_attention_heads = 8
        args.dropout = 0.1
        args.emb_dropout = 0.1
        args.attention_dropout = 0.1
        args.activation_dropout = 0.0
        args.max_seq_len = 256
        args.activation_fn = "gelu"
        args.mode = "infer"
        args.masked_token_loss = -1.0
        args.masked_coord_loss = -1.0
        args.masked_dist_loss = -1.0
        args.delta_pair_repr_norm_loss = -1.0
        base_architecture(args)
        
        # 创建模型
        class MockTask:
            def __init__(self, dictionary):
                self.dictionary = dictionary
        
        task = MockTask(atom_dict)
        model = UniMolModel.build_model(args, task)
        model.set_train(False)
        
        print("✅ MindSpore模型创建成功")
        
        # 准备输入数据
        atoms = ms.Tensor(test_data["atoms"], dtype=ms.int32).expand_dims(0)
        coords = ms.Tensor(test_data["coordinates"], dtype=ms.float32).expand_dims(0)
        
        # 创建距离和边类型
        n_atoms = atoms.shape[1]
        distance = ms.ops.zeros((1, n_atoms, n_atoms), ms.float32)
        edge_type = ms.ops.zeros((1, n_atoms, n_atoms), ms.int32)
        
        # 前向传播
        encoder_rep, encoder_pair_rep = model(
            src_tokens=atoms,
            src_distance=distance,
            src_coord=coords,
            src_edge_type=edge_type,
            features_only=True
        )
        
        print(f"✅ MindSpore前向传播成功")
        print(f"   encoder_rep shape: {encoder_rep.shape}")
        print(f"   encoder_pair_rep shape: {encoder_pair_rep.shape}")
        
        # 转换为numpy
        ms_results = {
            "encoder_rep": encoder_rep.asnumpy(),
            "encoder_pair_rep": encoder_pair_rep.asnumpy()
        }
        
        return ms_results
        
    except Exception as e:
        print(f"❌ MindSpore测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def test_pytorch_model(test_data):
    """测试PyTorch模型（如果可用）"""
    try:
        import torch
        print("\n=== 测试PyTorch模型 ===")
        print("⚠️  PyTorch版本测试需要原版UniMol代码")
        
        # 这里可以添加PyTorch版本的测试代码
        # 由于当前项目已经转换为MindSpore，这里仅作为占位符
        
        return None
        
    except Exception as e:
        print(f"❌ PyTorch测试失败: {str(e)}")
        return None

def compare_results(ms_results, pt_results):
    """比较MindSpore和PyTorch结果"""
    if ms_results is None or pt_results is None:
        print("⚠️  无法进行精度比较（其中一个结果为空）")
        return
    
    print("\n=== 精度对比结果 ===")
    
    for key in ms_results.keys():
        if key in pt_results:
            ms_arr = ms_results[key]
            pt_arr = pt_results[key]
            
            if ms_arr.shape != pt_arr.shape:
                print(f"❌ {key}: 形状不匹配 MS={ms_arr.shape} vs PT={pt_arr.shape}")
                continue
            
            abs_diff = np.abs(ms_arr - pt_arr)
            max_abs_diff = np.max(abs_diff)
            mean_abs_diff = np.mean(abs_diff)
            
            rel_diff = abs_diff / (np.abs(pt_arr) + 1e-8)
            max_rel_diff = np.max(rel_diff)
            mean_rel_diff = np.mean(rel_diff)
            
            print(f"📊 {key}:")
            print(f"   最大绝对误差: {max_abs_diff:.2e}")
            print(f"   平均绝对误差: {mean_abs_diff:.2e}")
            print(f"   最大相对误差: {max_rel_diff:.2e}")
            print(f"   平均相对误差: {mean_rel_diff:.2e}")
            
            if max_abs_diff < 1e-5 and max_rel_diff < 1e-5:
                print(f"   ✅ {key} 精度对齐良好")
            elif max_abs_diff < 1e-3 and max_rel_diff < 1e-3:
                print(f"   ⚠️  {key} 精度可接受")
            else:
                print(f"   ❌ {key} 精度差异较大")

def generate_report(ms_results, pt_results, output_dir):
    """生成测试报告"""
    report = {
        "timestamp": str(np.datetime64('now')),
        "mindspore_available": ms_results is not None,
        "pytorch_available": pt_results is not None,
        "results": {}
    }
    
    if ms_results:
        report["results"]["mindspore"] = {
            key: {
                "shape": list(arr.shape),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr))
            }
            for key, arr in ms_results.items()
        }
    
    if pt_results:
        report["results"]["pytorch"] = {
            key: {
                "shape": list(arr.shape),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "min": float(np.min(arr)),
                "max": float(np.max(arr))
            }
            for key, arr in pt_results.items()
        }
    
    # 保存报告
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "precision_validation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 测试报告已保存到: {report_path}")

def main():
    parser = argparse.ArgumentParser(description="UniMol精度验证")
    parser.add_argument("--output-dir", default="./validation_results", help="输出目录")
    parser.add_argument("--test-mindspore", action="store_true", default=True, help="测试MindSpore版本")
    parser.add_argument("--test-pytorch", action="store_true", help="测试PyTorch版本")
    
    args = parser.parse_args()
    
    print("🚀 开始UniMol精度验证")
    
    # 创建测试数据
    test_data = create_test_data()
    print(f"✅ 测试数据创建完成: {len(test_data['atoms'])} 个原子")
    
    # 测试结果
    ms_results = None
    pt_results = None
    
    # 测试MindSpore
    if args.test_mindspore and setup_mindspore():
        ms_results = test_mindspore_model(test_data)
    
    # 测试PyTorch
    if args.test_pytorch and setup_pytorch():
        pt_results = test_pytorch_model(test_data)
    
    # 比较结果
    compare_results(ms_results, pt_results)
    
    # 生成报告
    generate_report(ms_results, pt_results, args.output_dir)
    
    print("\n🎉 精度验证完成！")

if __name__ == "__main__":
    main() 
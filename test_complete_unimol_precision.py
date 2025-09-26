#!/usr/bin/env python3
"""
完整版UniMol模型精度验证
使用真实的UniMolModel进行PyTorch vs MindSpore精度对比
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
import subprocess
import pickle
import tempfile

def create_unimol_test_data(seed=42):
    """创建UniMol模型的完整测试数据"""
    np.random.seed(seed)
    
    batch_size = 2
    max_atoms = 6  # 适中大小便于调试
    
    # 原子tokens (1-119为原子类型，0为padding)
    src_tokens = np.random.randint(1, 50, (batch_size, max_atoms))
    src_tokens[:, -1:] = 0  # 添加padding
    
    # 原子坐标
    src_coord = np.random.randn(batch_size, max_atoms, 3).astype(np.float32)
    
    # 距离矩阵
    src_distance = np.random.uniform(1.0, 5.0, (batch_size, max_atoms, max_atoms)).astype(np.float32)
    # 对角线设为0，确保对称性
    for b in range(batch_size):
        for i in range(max_atoms):
            src_distance[b, i, i] = 0.0
            for j in range(i+1, max_atoms):
                src_distance[b, j, i] = src_distance[b, i, j]
    
    # 边类型矩阵
    src_edge_type = np.zeros((batch_size, max_atoms, max_atoms), dtype=np.int64)
    
    return {
        'src_tokens': src_tokens,
        'src_coord': src_coord,
        'src_distance': src_distance,
        'src_edge_type': src_edge_type,
        'batch_size': batch_size,
        'max_atoms': max_atoms
    }

def create_unimol_args():
    """创建完整的UniMol参数"""
    class Args:
        def __init__(self):
            # 模型结构参数
            self.encoder_layers = 2  # 减少层数便于调试
            self.encoder_embed_dim = 64  # 减小维度便于调试
            self.encoder_ffn_embed_dim = 128
            self.encoder_attention_heads = 4
            
            # Dropout参数
            self.dropout = 0.0
            self.emb_dropout = 0.0
            self.attention_dropout = 0.0
            self.activation_dropout = 0.0
            self.pooler_dropout = 0.0
            
            # 激活函数
            self.activation_fn = 'gelu'
            self.pooler_activation_fn = 'tanh'
            
            # 其他参数
            self.post_ln = False
            self.max_seq_len = 512
            self.no_token_positional_embeddings = True
            
            # 损失函数相关
            self.masked_token_loss = -1.0
            self.masked_coord_loss = -1.0
            self.masked_dist_loss = -1.0
            self.x_norm_loss = -1.0
            self.delta_pair_repr_norm_loss = -1.0
            
            # 模式
            self.mode = 'infer'
    
    return Args()

def test_pytorch_complete_unimol():
    """在独立进程中测试完整的PyTorch UniMol"""
    print("🔥 PyTorch完整UniMol测试:")
    
    # 创建测试数据和参数
    test_data = create_unimol_test_data(seed=42)
    args = create_unimol_args()
    
    # 创建临时文件
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.pkl') as f:
        pickle.dump({'test_data': test_data, 'args': args}, f)
        temp_file = f.name
    
    # 创建PyTorch测试脚本
    pytorch_script = f'''
import sys
import numpy as np
import pickle
import torch
import torch.nn as nn
from pathlib import Path

# 添加PyTorch UniMol路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root / "pytorch_unimol"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

try:
    # 导入PyTorch UniMol
    from unimol.models.unimol import UniMolModel
    
    # 加载数据
    with open(r"{temp_file}", "rb") as f:
        data = pickle.load(f)
    
    test_data = data['test_data']
    args = data['args']
    
    # 创建字典
    class Dictionary:
        def __init__(self):
            self.symbols = ['<pad>', '<unk>'] + [f'atom_{{i}}' for i in range(1, 120)]
            self.count = [0] * len(self.symbols)
            self.indices = {{s: i for i, s in enumerate(self.symbols)}}
        
        def __len__(self):
            return len(self.symbols)
        
        def pad(self):
            return 0
        
        def unk(self):
            return 1
    
    dictionary = Dictionary()
    
    # 创建PyTorch UniMol模型
    print("创建PyTorch UniMol模型...")
    pt_model = UniMolModel(args, dictionary)
    pt_model.eval()
    
    # 保存所有权重
    state_dict = {{}}
    for name, param in pt_model.named_parameters():
        state_dict[name] = param.detach().clone().numpy()
    
    print(f"保存了 {{len(state_dict)}} 个参数")
    
    # 转换输入
    pt_tokens = torch.from_numpy(test_data['src_tokens']).long()
    pt_distance = torch.from_numpy(test_data['src_distance'])
    pt_coord = torch.from_numpy(test_data['src_coord'])
    pt_edge_type = torch.from_numpy(test_data['src_edge_type'])
    
    print("执行PyTorch前向传播...")
    with torch.no_grad():
        pt_result = pt_model(
            src_tokens=pt_tokens,
            src_distance=pt_distance,
            src_coord=pt_coord,
            src_edge_type=pt_edge_type
        )
    
    # 处理输出
    if isinstance(pt_result, tuple):
        pt_encoder_rep, pt_encoder_pair_rep = pt_result
        print(f"PyTorch输出: encoder_rep={{pt_encoder_rep.shape}}, encoder_pair_rep={{pt_encoder_pair_rep.shape}}")
        
        result = {{
            'encoder_rep': pt_encoder_rep.detach().numpy(),
            'encoder_pair_rep': pt_encoder_pair_rep.detach().numpy() if pt_encoder_pair_rep is not None else None,
            'state_dict': state_dict,
            'success': True
        }}
    else:
        print(f"PyTorch输出: {{pt_result.shape}}")
        result = {{
            'encoder_rep': pt_result.detach().numpy(),
            'encoder_pair_rep': None,
            'state_dict': state_dict,
            'success': True
        }}
    
    # 保存结果
    with open(r"{temp_file.replace('.pkl', '_pt_result.pkl')}", "wb") as f:
        pickle.dump(result, f)
    
    print("PyTorch测试成功完成")

except Exception as e:
    print(f"PyTorch测试失败: {{e}}")
    import traceback
    traceback.print_exc()
    
    # 保存错误结果
    result = {{
        'success': False,
        'error': str(e),
        'traceback': traceback.format_exc()
    }}
    
    with open(r"{temp_file.replace('.pkl', '_pt_result.pkl')}", "wb") as f:
        pickle.dump(result, f)
'''
    
    # 写入脚本文件
    script_file = temp_file.replace('.pkl', '_pt_script.py')
    with open(script_file, 'w', encoding='utf-8') as f:
        f.write(pytorch_script)
    
    try:
        # 运行PyTorch脚本
        result = subprocess.run([
            sys.executable, script_file
        ], capture_output=True, text=True, timeout=120, cwd=Path(__file__).parent)
        
        print(f"   脚本输出: {result.stdout}")
        if result.stderr:
            print(f"   脚本错误: {result.stderr}")
        
        if result.returncode != 0:
            print(f"   ❌ PyTorch脚本执行失败 (返回码: {result.returncode})")
            return None
        
        # 加载结果
        result_file = temp_file.replace('.pkl', '_pt_result.pkl')
        with open(result_file, 'rb') as f:
            pt_result = pickle.load(f)
        
        if not pt_result.get('success', False):
            print(f"   ❌ PyTorch模型执行失败: {pt_result.get('error', 'Unknown error')}")
            return None
        
        print("   ✅ PyTorch完整UniMol测试成功")
        return pt_result
        
    except subprocess.TimeoutExpired:
        print("   ❌ PyTorch脚本执行超时")
        return None
    except Exception as e:
        print(f"   ❌ PyTorch测试失败: {e}")
        return None
    finally:
        # 清理临时文件
        try:
            os.unlink(temp_file)
            os.unlink(script_file)
            result_file = temp_file.replace('.pkl', '_pt_result.pkl')
            if os.path.exists(result_file):
                os.unlink(result_file)
        except:
            pass

def test_mindspore_complete_unimol(pt_result):
    """测试完整的MindSpore UniMol"""
    print("\n⚡ MindSpore完整UniMol测试:")
    
    # 添加MindSpore路径
    project_root = Path(__file__).parent.absolute()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "unicore"))
    sys.path.insert(0, str(project_root / "unimol"))
    
    import mindspore as ms
    from mindspore import nn
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    try:
        # 导入MindSpore UniMol
        from unimol.models.unimol import UniMolModel
        
        # 创建测试数据和参数
        test_data = create_unimol_test_data(seed=42)
        args = create_unimol_args()
        
        # 创建字典
        class Dictionary:
            def __init__(self):
                self.symbols = ['<pad>', '<unk>'] + [f'atom_{i}' for i in range(1, 120)]
                self.count = [0] * len(self.symbols)
                self.indices = {s: i for i, s in enumerate(self.symbols)}
            
            def __len__(self):
                return len(self.symbols)
            
            def pad(self):
                return 0
            
            def unk(self):
                return 1
        
        dictionary = Dictionary()
        
        print("   🔧 创建MindSpore UniMol模型...")
        ms_model = UniMolModel(args, dictionary)
        
        print("   🔄 复制PyTorch权重到MindSpore...")
        pt_state_dict = pt_result['state_dict']
        
        # 权重映射和复制
        weight_copied = 0
        weight_failed = 0
        
        for pt_name, pt_weight in pt_state_dict.items():
            try:
                # 寻找对应的MindSpore参数
                ms_param = None
                for ms_name, ms_p in ms_model.parameters_and_names():
                    if ms_name == pt_name or ms_name.replace('.', '_') == pt_name.replace('.', '_'):
                        ms_param = ms_p
                        break
                
                if ms_param is not None:
                    # 检查形状兼容性
                    if ms_param.shape == pt_weight.shape:
                        ms_param.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                        weight_copied += 1
                    elif len(ms_param.shape) == len(pt_weight.shape) == 2:
                        # 处理Linear层的权重转置
                        if ms_param.shape == (pt_weight.shape[1], pt_weight.shape[0]):
                            ms_param.set_data(ms.Tensor(pt_weight.T, dtype=ms.float32))
                            weight_copied += 1
                        else:
                            weight_failed += 1
                    else:
                        weight_failed += 1
                else:
                    weight_failed += 1
                    
            except Exception as e:
                weight_failed += 1
        
        print(f"   📊 权重复制结果: 成功{weight_copied}个, 失败{weight_failed}个")
        
        # 转换输入
        ms_tokens = ms.Tensor(test_data['src_tokens'].astype(np.int32))
        ms_distance = ms.Tensor(test_data['src_distance'])
        ms_coord = ms.Tensor(test_data['src_coord'])
        ms_edge_type = ms.Tensor(test_data['src_edge_type'].astype(np.int32))
        
        print("   🚀 执行MindSpore前向传播...")
        ms_result = ms_model(
            src_tokens=ms_tokens,
            src_distance=ms_distance,
            src_coord=ms_coord,
            src_edge_type=ms_edge_type
        )
        
        # 处理输出
        if isinstance(ms_result, tuple):
            ms_encoder_rep, ms_encoder_pair_rep = ms_result
            print(f"   📊 MindSpore输出: encoder_rep={ms_encoder_rep.shape}, encoder_pair_rep={ms_encoder_pair_rep.shape}")
            
            return {
                'encoder_rep': ms_encoder_rep.asnumpy(),
                'encoder_pair_rep': ms_encoder_pair_rep.asnumpy() if ms_encoder_pair_rep is not None else None,
                'success': True
            }
        else:
            print(f"   📊 MindSpore输出: {ms_result.shape}")
            return {
                'encoder_rep': ms_result.asnumpy(),
                'encoder_pair_rep': None,
                'success': True
            }
        
    except Exception as e:
        print(f"   ❌ MindSpore测试失败: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}

def compare_complete_unimol_outputs(pt_result, ms_result, tolerance=1e-4):
    """比较完整UniMol模型的输出"""
    print(f"\n🎯 完整UniMol模型精度对比:")
    print("=" * 50)
    
    if not pt_result.get('success', False) or not ms_result.get('success', False):
        print("❌ 无法进行对比，模型执行失败")
        return False
    
    # 比较encoder_rep
    pt_encoder_rep = pt_result['encoder_rep']
    ms_encoder_rep = ms_result['encoder_rep']
    
    print(f"📊 Encoder Representation对比:")
    print(f"   PyTorch形状: {pt_encoder_rep.shape}")
    print(f"   MindSpore形状: {ms_encoder_rep.shape}")
    
    if pt_encoder_rep.shape != ms_encoder_rep.shape:
        print(f"   ❌ 形状不匹配")
        return False
    
    # 精度分析
    abs_diff = np.abs(pt_encoder_rep - ms_encoder_rep)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    relative_diff = max_diff / (np.max(np.abs(pt_encoder_rep)) + 1e-8)
    
    print(f"   最大绝对误差: {max_diff:.2e}")
    print(f"   平均绝对误差: {mean_diff:.2e}")
    print(f"   最大相对误差: {relative_diff:.2e}")
    
    encoder_rep_ok = max_diff < tolerance
    
    if encoder_rep_ok:
        print(f"   ✅ Encoder Representation精度验证通过")
    else:
        print(f"   ❌ Encoder Representation精度验证失败")
    
    # 比较encoder_pair_rep（如果存在）
    pair_rep_ok = True
    if pt_result.get('encoder_pair_rep') is not None and ms_result.get('encoder_pair_rep') is not None:
        pt_pair_rep = pt_result['encoder_pair_rep']
        ms_pair_rep = ms_result['encoder_pair_rep']
        
        print(f"\n📊 Encoder Pair Representation对比:")
        print(f"   PyTorch形状: {pt_pair_rep.shape}")
        print(f"   MindSpore形状: {ms_pair_rep.shape}")
        
        if pt_pair_rep.shape == ms_pair_rep.shape:
            pair_abs_diff = np.abs(pt_pair_rep - ms_pair_rep)
            pair_max_diff = np.max(pair_abs_diff)
            pair_mean_diff = np.mean(pair_abs_diff)
            
            print(f"   最大绝对误差: {pair_max_diff:.2e}")
            print(f"   平均绝对误差: {pair_mean_diff:.2e}")
            
            pair_rep_ok = pair_max_diff < tolerance
            
            if pair_rep_ok:
                print(f"   ✅ Encoder Pair Representation精度验证通过")
            else:
                print(f"   ❌ Encoder Pair Representation精度验证失败")
        else:
            print(f"   ❌ 形状不匹配")
            pair_rep_ok = False
    
    # 总体结果
    overall_success = encoder_rep_ok and pair_rep_ok
    
    print(f"\n🏆 完整UniMol模型精度验证结果:")
    if overall_success:
        print(f"   ✅ 验证通过 (误差 < {tolerance:.0e})")
        print(f"   🎉 完整UniMol模型从PyTorch到MindSpore迁移成功!")
    else:
        print(f"   ❌ 验证失败 (误差 >= {tolerance:.0e})")
        print(f"   需要进一步优化权重复制和模型实现")
    
    return overall_success

def main():
    """主函数"""
    print("🎯 完整版UniMol模型精度验证")
    print("使用真实的UniMolModel进行PyTorch vs MindSpore对比")
    print("=" * 60)
    
    # 测试PyTorch完整UniMol
    pt_result = test_pytorch_complete_unimol()
    if pt_result is None:
        print("❌ PyTorch测试失败，无法继续")
        return 1
    
    # 测试MindSpore完整UniMol
    ms_result = test_mindspore_complete_unimol(pt_result)
    if ms_result is None or not ms_result.get('success', False):
        print("❌ MindSpore测试失败，无法继续")
        return 1
    
    # 精度对比
    success = compare_complete_unimol_outputs(pt_result, ms_result, tolerance=1e-4)
    
    if success:
        print(f"\n🎉 结论: 完整UniMol模型精度验证成功!")
        return 0
    else:
        print(f"\n❌ 结论: 完整UniMol模型精度验证失败")
        return 1

if __name__ == "__main__":
    exit(main()) 
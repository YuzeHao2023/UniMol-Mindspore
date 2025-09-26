#!/usr/bin/env python3
"""
完整版UniMol模型精度验证
直接在同一进程中测试，避免序列化问题
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def create_unimol_test_data(seed=42):
    """创建UniMol模型的完整测试数据"""
    np.random.seed(seed)
    
    batch_size = 2
    max_atoms = 5  # 小规模便于调试
    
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

# 全局Args类，避免序列化问题
class UniMolArgs:
    def __init__(self):
        # 模型结构参数
        self.encoder_layers = 2
        self.encoder_embed_dim = 64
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

def test_pytorch_unimol_isolated():
    """使用subprocess测试PyTorch，避免导入冲突"""
    print("🔥 PyTorch完整UniMol测试:")
    
    import subprocess
    
    # 创建独立的PyTorch测试脚本
    pytorch_script = '''
import sys
import numpy as np
import torch
from pathlib import Path

# 添加PyTorch路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root / "pytorch_unimol"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

try:
    from unimol.models.unimol import UniMolModel
    
    # 创建测试数据
    batch_size = 2
    max_atoms = 5
    
    src_tokens = np.random.randint(1, 50, (batch_size, max_atoms))
    src_tokens[:, -1:] = 0
    
    src_coord = np.random.randn(batch_size, max_atoms, 3).astype(np.float32)
    
    src_distance = np.random.uniform(1.0, 5.0, (batch_size, max_atoms, max_atoms)).astype(np.float32)
    for b in range(batch_size):
        for i in range(max_atoms):
            src_distance[b, i, i] = 0.0
            for j in range(i+1, max_atoms):
                src_distance[b, j, i] = src_distance[b, i, j]
    
    src_edge_type = np.zeros((batch_size, max_atoms, max_atoms), dtype=np.int64)
    
    # 创建参数和字典
    class Args:
        def __init__(self):
            self.encoder_layers = 2
            self.encoder_embed_dim = 64
            self.encoder_ffn_embed_dim = 128
            self.encoder_attention_heads = 4
            self.dropout = 0.0
            self.emb_dropout = 0.0
            self.attention_dropout = 0.0
            self.activation_dropout = 0.0
            self.pooler_dropout = 0.0
            self.activation_fn = 'gelu'
            self.pooler_activation_fn = 'tanh'
            self.post_ln = False
            self.max_seq_len = 512
            self.no_token_positional_embeddings = True
            self.masked_token_loss = -1.0
            self.masked_coord_loss = -1.0
            self.masked_dist_loss = -1.0
            self.x_norm_loss = -1.0
            self.delta_pair_repr_norm_loss = -1.0
            self.mode = 'infer'
    
    class Dictionary:
        def __init__(self):
            self.symbols = ['<pad>', '<unk>'] + [f'atom_{i}' for i in range(1, 120)]
        
        def __len__(self):
            return len(self.symbols)
        
        def pad(self):
            return 0
        
        def unk(self):
            return 1
    
    args = Args()
    dictionary = Dictionary()
    
    # 创建模型
    print("创建PyTorch UniMol模型...")
    pt_model = UniMolModel(args, dictionary)
    pt_model.eval()
    
    # 转换输入
    pt_tokens = torch.from_numpy(src_tokens).long()
    pt_distance = torch.from_numpy(src_distance)
    pt_coord = torch.from_numpy(src_coord)
    pt_edge_type = torch.from_numpy(src_edge_type)
    
    print("执行PyTorch前向传播...")
    with torch.no_grad():
        pt_result = pt_model(
            src_tokens=pt_tokens,
            src_distance=pt_distance,
            src_coord=pt_coord,
            src_edge_type=pt_edge_type
        )
    
    # 处理输出并保存权重
    if isinstance(pt_result, tuple):
        encoder_rep, encoder_pair_rep = pt_result
        print(f"PyTorch输出: encoder_rep={encoder_rep.shape}")
        if encoder_pair_rep is not None:
            print(f"PyTorch输出: encoder_pair_rep={encoder_pair_rep.shape}")
        
        # 保存关键权重到文件
        key_weights = {}
        for name, param in pt_model.named_parameters():
            if 'embed_tokens' in name or 'gbf' in name or 'self_attn' in name or 'layer_norm' in name:
                key_weights[name] = param.detach().numpy()
        
        np.savez('pytorch_unimol_weights.npz', 
                encoder_rep=encoder_rep.detach().numpy(),
                encoder_pair_rep=encoder_pair_rep.detach().numpy() if encoder_pair_rep is not None else np.array([]),
                **key_weights)
        
        print(f"保存了{len(key_weights)}个关键权重")
        print("PyTorch测试成功")
    else:
        print(f"PyTorch输出: {pt_result.shape}")
        np.savez('pytorch_unimol_weights.npz', 
                encoder_rep=pt_result.detach().numpy(),
                encoder_pair_rep=np.array([]))
        print("PyTorch测试成功")

except Exception as e:
    print(f"PyTorch测试失败: {e}")
    import traceback
    traceback.print_exc()
    # 保存错误标记
    np.savez('pytorch_unimol_weights.npz', error=str(e))
'''
    
    # 写入临时脚本文件
    script_file = 'temp_pytorch_test.py'
    with open(script_file, 'w', encoding='utf-8') as f:
        f.write(pytorch_script)
    
    try:
        # 运行PyTorch脚本
        result = subprocess.run([
            sys.executable, script_file
        ], capture_output=True, text=True, timeout=120)
        
        print(f"   脚本输出: {result.stdout}")
        if result.stderr:
            print(f"   脚本错误: {result.stderr}")
        
        # 检查是否有结果文件
        if os.path.exists('pytorch_unimol_weights.npz'):
            data = np.load('pytorch_unimol_weights.npz', allow_pickle=True)
            if 'error' in data:
                print(f"   ❌ PyTorch执行失败: {data['error']}")
                return None
            
            print("   ✅ PyTorch完整UniMol测试成功")
            return dict(data)
        else:
            print("   ❌ 未找到PyTorch结果文件")
            return None
            
    except subprocess.TimeoutExpired:
        print("   ❌ PyTorch脚本执行超时")
        return None
    except Exception as e:
        print(f"   ❌ PyTorch测试失败: {e}")
        return None
    finally:
        # 清理临时文件
        try:
            if os.path.exists(script_file):
                os.unlink(script_file)
        except:
            pass

def test_mindspore_unimol(pt_result):
    """测试MindSpore完整UniMol"""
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
        
        # 创建相同的测试数据
        test_data = create_unimol_test_data(seed=42)
        args = UniMolArgs()
        dictionary = Dictionary()
        
        print("   🔧 创建MindSpore UniMol模型...")
        ms_model = UniMolModel(args, dictionary)
        
        # 尝试复制关键权重
        print("   🔄 复制关键PyTorch权重...")
        weight_copied = 0
        
        for pt_name in pt_result.keys():
            if pt_name in ['encoder_rep', 'encoder_pair_rep', 'error']:
                continue
                
            pt_weight = pt_result[pt_name]
            
            # 查找对应的MindSpore参数
            for ms_name, ms_param in ms_model.parameters_and_names():
                if pt_name == ms_name or pt_name.replace('.', '_') in ms_name:
                    try:
                        if ms_param.shape == pt_weight.shape:
                            ms_param.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                            weight_copied += 1
                            break
                        elif len(ms_param.shape) == len(pt_weight.shape) == 2:
                            # 处理权重转置
                            if ms_param.shape == (pt_weight.shape[1], pt_weight.shape[0]):
                                ms_param.set_data(ms.Tensor(pt_weight.T, dtype=ms.float32))
                                weight_copied += 1
                                break
                    except Exception:
                        continue
        
        print(f"   📊 成功复制{weight_copied}个权重参数")
        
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
            print(f"   📊 MindSpore输出: encoder_rep={ms_encoder_rep.shape}")
            if ms_encoder_pair_rep is not None:
                print(f"   📊 MindSpore输出: encoder_pair_rep={ms_encoder_pair_rep.shape}")
            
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

def compare_outputs(pt_result, ms_result, tolerance=1e-4):
    """比较输出精度"""
    print(f"\n🎯 完整UniMol模型精度对比:")
    print("=" * 50)
    
    if not ms_result.get('success', False):
        print("❌ MindSpore执行失败，无法对比")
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
    
    print(f"   最大绝对误差: {max_diff:.2e}")
    print(f"   平均绝对误差: {mean_diff:.2e}")
    print(f"   目标阈值: {tolerance:.0e}")
    
    # 统计超过阈值的元素
    over_threshold = np.sum(abs_diff > tolerance)
    total_elements = abs_diff.size
    
    print(f"   超过阈值元素: {over_threshold}/{total_elements} ({over_threshold/total_elements*100:.2f}%)")
    
    success = max_diff < tolerance
    
    if success:
        print(f"   ✅ 精度验证通过")
    else:
        print(f"   ❌ 精度验证失败")
        
        # 显示最大差异位置
        max_idx = np.unravel_index(np.argmax(abs_diff), abs_diff.shape)
        print(f"   最大差异位置: {max_idx}")
        print(f"   PyTorch值: {pt_encoder_rep[max_idx]:.8f}")
        print(f"   MindSpore值: {ms_encoder_rep[max_idx]:.8f}")
    
    return success

def main():
    """主函数"""
    print("🎯 完整版UniMol模型精度验证")
    print("使用真实的UniMolModel进行精度对比")
    print("=" * 60)
    
    # 测试PyTorch
    pt_result = test_pytorch_unimol_isolated()
    if pt_result is None:
        print("❌ PyTorch测试失败")
        return 1
    
    # 测试MindSpore
    ms_result = test_mindspore_unimol(pt_result)
    if not ms_result.get('success', False):
        print("❌ MindSpore测试失败")
        return 1
    
    # 精度对比
    success = compare_outputs(pt_result, ms_result, tolerance=1e-4)
    
    # 清理文件
    try:
        if os.path.exists('pytorch_unimol_weights.npz'):
            os.unlink('pytorch_unimol_weights.npz')
    except:
        pass
    
    if success:
        print(f"\n🎉 结论: 完整UniMol模型精度验证成功!")
        print("✅ PyTorch和MindSpore完整模型输出误差在可接受范围内")
        return 0
    else:
        print(f"\n❌ 结论: 完整UniMol模型精度验证失败")
        print("需要进一步优化MindSpore实现或权重复制")
        return 1

if __name__ == "__main__":
    exit(main()) 
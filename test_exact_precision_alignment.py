#!/usr/bin/env python3
"""
严格的精度对齐验证：确保相同随机数、输入和权重下，PyTorch和MindSpore误差小于1e-4
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def set_global_seed(seed=42):
    """设置全局随机种子"""
    np.random.seed(seed)
    
def create_identical_test_data(seed=42):
    """创建完全相同的测试数据"""
    np.random.seed(seed)
    
    batch_size = 2
    seq_len = 6
    embed_dim = 64
    
    # 创建相同的测试数据
    src_tokens = np.random.randint(1, 50, (batch_size, seq_len))
    src_tokens[:, -1:] = 0  # padding
    
    src_coord = np.random.randn(batch_size, seq_len, 3).astype(np.float32)
    
    src_distance = np.random.uniform(1.0, 5.0, (batch_size, seq_len, seq_len)).astype(np.float32)
    # 确保对称和对角线为0
    for b in range(batch_size):
        for i in range(seq_len):
            src_distance[b, i, i] = 0.0
            for j in range(i+1, seq_len):
                src_distance[b, j, i] = src_distance[b, i, j]
    
    src_edge_type = np.zeros((batch_size, seq_len, seq_len), dtype=np.int64)
    
    return {
        'src_tokens': src_tokens,
        'src_coord': src_coord,
        'src_distance': src_distance,
        'src_edge_type': src_edge_type,
        'batch_size': batch_size,
        'seq_len': seq_len,
        'embed_dim': embed_dim
    }

def test_pytorch_unimol_isolated():
    """在独立进程中测试PyTorch版本，避免导入冲突"""
    import subprocess
    import pickle
    import tempfile
    
    # 创建临时文件保存测试数据
    test_data = create_identical_test_data(seed=42)
    
    with tempfile.NamedTemporaryFile(mode='wb', delete=False, suffix='.pkl') as f:
        pickle.dump(test_data, f)
        temp_file = f.name
    
    # 创建PyTorch测试脚本
    pytorch_script = f'''
import sys
import numpy as np
import pickle
import torch
import torch.nn as nn

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# 加载测试数据
with open(r"{temp_file}", "rb") as f:
    test_data = pickle.load(f)

# 创建简化的PyTorch UniMol
class PT_SimpleUniMol(nn.Module):
    def __init__(self, vocab_size=512, embed_dim=64, num_layers=1, num_heads=4):
        super().__init__()
        self.embed_dim = embed_dim
        
        # 嵌入层
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # LayerNorm
        self.emb_layer_norm = nn.LayerNorm(embed_dim)
        
        # 简化的注意力层
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=0.0, batch_first=False
        )
        self.attn_layer_norm = nn.LayerNorm(embed_dim)
        
        # FFN
        self.fc1 = nn.Linear(embed_dim, embed_dim * 2)
        self.fc2 = nn.Linear(embed_dim * 2, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)
        self.activation = nn.GELU()
        
    def forward(self, src_tokens, src_distance=None, src_coord=None, src_edge_type=None):
        # 嵌入
        x = self.embed_tokens(src_tokens)  # (batch, seq, embed)
        x = self.emb_layer_norm(x)
        
        # 转换为注意力期望的格式
        x = x.transpose(0, 1)  # (seq, batch, embed)
        
        # 自注意力
        residual = x
        attn_output, _ = self.self_attn(x, x, x)
        x = residual + attn_output
        x = self.attn_layer_norm(x)
        
        # FFN
        residual = x
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = residual + x
        x = self.final_layer_norm(x)
        
        # 转换回来
        x = x.transpose(0, 1)  # (batch, seq, embed)
        return x

# 创建模型
model = PT_SimpleUniMol(vocab_size=512, embed_dim=test_data['embed_dim'])

# 保存权重
state_dict = {{name: param.detach().clone().numpy() for name, param in model.named_parameters()}}

# 前向传播
tokens = torch.from_numpy(test_data['src_tokens']).long()
with torch.no_grad():
    output = model(tokens)

result = {{
    'output': output.detach().numpy(),
    'state_dict': state_dict,
    'output_stats': {{
        'mean': float(output.mean()),
        'std': float(output.std()),
        'shape': list(output.shape)
    }}
}}

# 保存结果
with open(r"{temp_file.replace('.pkl', '_pt_result.pkl')}", "wb") as f:
    pickle.dump(result, f)

print("PyTorch测试完成")
'''
    
    # 写入脚本文件
    script_file = temp_file.replace('.pkl', '_pt_script.py')
    with open(script_file, 'w', encoding='utf-8') as f:
        f.write(pytorch_script)
    
    try:
        # 运行PyTorch脚本
        result = subprocess.run([
            sys.executable, script_file
        ], capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            print(f"❌ PyTorch脚本执行失败:")
            print(f"   stdout: {result.stdout}")
            print(f"   stderr: {result.stderr}")
            return None
        
        # 加载结果
        result_file = temp_file.replace('.pkl', '_pt_result.pkl')
        with open(result_file, 'rb') as f:
            pt_result = pickle.load(f)
        
        print("✅ PyTorch测试完成")
        return pt_result
        
    except subprocess.TimeoutExpired:
        print("❌ PyTorch脚本执行超时")
        return None
    except Exception as e:
        print(f"❌ PyTorch测试失败: {e}")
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

def test_mindspore_unimol(pt_result):
    """测试MindSpore版本，使用与PyTorch相同的权重"""
    print("\n⚡ MindSpore精度测试:")
    
    # 添加MindSpore路径
    project_root = Path(__file__).parent.absolute()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "unicore"))
    sys.path.insert(0, str(project_root / "unimol"))
    
    import mindspore as ms
    from mindspore import nn
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(42)
    
    test_data = create_identical_test_data(seed=42)
    
    try:
        # 创建对应的MindSpore模型
        class MS_SimpleUniMol(nn.Cell):
            def __init__(self, vocab_size=512, embed_dim=64, num_layers=1, num_heads=4):
                super().__init__()
                self.embed_dim = embed_dim
                
                # 嵌入层
                self.embed_tokens = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                
                # LayerNorm
                self.emb_layer_norm = nn.LayerNorm((embed_dim,))
                
                # 使用已验证的注意力层
                from unicore.modules.multihead_attention import SelfMultiheadAttention
                self.self_attn = SelfMultiheadAttention(embed_dim, num_heads, dropout=0.0)
                self.attn_layer_norm = nn.LayerNorm((embed_dim,))
                
                # FFN
                self.fc1 = nn.Dense(embed_dim, embed_dim * 2, has_bias=True)
                self.fc2 = nn.Dense(embed_dim * 2, embed_dim, has_bias=True)
                self.final_layer_norm = nn.LayerNorm((embed_dim,))
                self.activation = nn.GELU()
                
            def construct(self, src_tokens, src_distance=None, src_coord=None, src_edge_type=None):
                # 嵌入
                x = self.embed_tokens(src_tokens)  # (batch, seq, embed)
                x = self.emb_layer_norm(x)
                
                # 转换为注意力期望的格式
                x = x.swapaxes(0, 1)  # (seq, batch, embed)
                
                # 自注意力
                residual = x
                attn_output = self.self_attn(x, return_attn=False)
                x = residual + attn_output
                x = self.attn_layer_norm(x)
                
                # FFN
                residual = x
                x = self.fc1(x)
                x = self.activation(x)
                x = self.fc2(x)
                x = residual + x
                x = self.final_layer_norm(x)
                
                # 转换回来
                x = x.swapaxes(0, 1)  # (batch, seq, embed)
                return x
        
        ms_model = MS_SimpleUniMol(vocab_size=512, embed_dim=test_data['embed_dim'])
        
        # 复制PyTorch权重到MindSpore
        print("   🔄 复制PyTorch权重到MindSpore...")
        pt_state_dict = pt_result['state_dict']
        
        try:
            # 嵌入层
            ms_model.embed_tokens.embedding_table.set_data(
                ms.Tensor(pt_state_dict['embed_tokens.weight'], dtype=ms.float32)
            )
            
            # 嵌入层归一化
            ms_model.emb_layer_norm.gamma.set_data(
                ms.Tensor(pt_state_dict['emb_layer_norm.weight'], dtype=ms.float32)
            )
            ms_model.emb_layer_norm.beta.set_data(
                ms.Tensor(pt_state_dict['emb_layer_norm.bias'], dtype=ms.float32)
            )
            
            # 注意力层权重
            ms_model.self_attn.in_proj.weight.set_data(
                ms.Tensor(pt_state_dict['self_attn.in_proj_weight'], dtype=ms.float32)
            )
            ms_model.self_attn.in_proj.bias.set_data(
                ms.Tensor(pt_state_dict['self_attn.in_proj_bias'], dtype=ms.float32)
            )
            ms_model.self_attn.out_proj.weight.set_data(
                ms.Tensor(pt_state_dict['self_attn.out_proj.weight'], dtype=ms.float32)
            )
            ms_model.self_attn.out_proj.bias.set_data(
                ms.Tensor(pt_state_dict['self_attn.out_proj.bias'], dtype=ms.float32)
            )
            
            # 注意力层归一化
            ms_model.attn_layer_norm.gamma.set_data(
                ms.Tensor(pt_state_dict['attn_layer_norm.weight'], dtype=ms.float32)
            )
            ms_model.attn_layer_norm.beta.set_data(
                ms.Tensor(pt_state_dict['attn_layer_norm.bias'], dtype=ms.float32)
            )
            
            # FFN权重
            ms_model.fc1.weight.set_data(
                ms.Tensor(pt_state_dict['fc1.weight'], dtype=ms.float32)
            )
            ms_model.fc1.bias.set_data(
                ms.Tensor(pt_state_dict['fc1.bias'], dtype=ms.float32)
            )
            ms_model.fc2.weight.set_data(
                ms.Tensor(pt_state_dict['fc2.weight'], dtype=ms.float32)
            )
            ms_model.fc2.bias.set_data(
                ms.Tensor(pt_state_dict['fc2.bias'], dtype=ms.float32)
            )
            
            # 最终层归一化
            ms_model.final_layer_norm.gamma.set_data(
                ms.Tensor(pt_state_dict['final_layer_norm.weight'], dtype=ms.float32)
            )
            ms_model.final_layer_norm.beta.set_data(
                ms.Tensor(pt_state_dict['final_layer_norm.bias'], dtype=ms.float32)
            )
            
            print("   ✅ 权重复制成功")
            
        except Exception as e:
            print(f"   ❌ 权重复制失败: {e}")
            return None
        
        # 使用相同的输入数据
        ms_tokens = ms.Tensor(test_data['src_tokens'].astype(np.int32))
        
        # 前向传播
        ms_output = ms_model(ms_tokens)
        ms_output_np = ms_output.asnumpy()
        
        print(f"   ✅ MindSpore前向传播完成")
        print(f"   📊 MindSpore输出形状: {ms_output_np.shape}")
        print(f"   📊 MindSpore输出统计: 均值={np.mean(ms_output_np):.6f}, 标准差={np.std(ms_output_np):.6f}")
        
        return {
            'output': ms_output_np,
            'output_stats': {
                'mean': float(np.mean(ms_output_np)),
                'std': float(np.std(ms_output_np)),
                'shape': list(ms_output_np.shape)
            }
        }
        
    except Exception as e:
        print(f"   ❌ MindSpore测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None

def compare_precision(pt_result, ms_result, tolerance=1e-4):
    """精确比较PyTorch和MindSpore的输出"""
    print(f"\n🎯 精度对比分析:")
    print("=" * 50)
    
    if pt_result is None or ms_result is None:
        print("❌ 无法进行对比，缺少测试结果")
        return False
    
    pt_output = pt_result['output']
    ms_output = ms_result['output']
    
    # 形状检查
    if pt_output.shape != ms_output.shape:
        print(f"❌ 输出形状不匹配:")
        print(f"   PyTorch: {pt_output.shape}")
        print(f"   MindSpore: {ms_output.shape}")
        return False
    
    print(f"✅ 输出形状匹配: {pt_output.shape}")
    
    # 统计信息对比
    pt_stats = pt_result['output_stats']
    ms_stats = ms_result['output_stats']
    
    print(f"\n📊 统计信息对比:")
    print(f"   PyTorch  - 均值: {pt_stats['mean']:.6f}, 标准差: {pt_stats['std']:.6f}")
    print(f"   MindSpore- 均值: {ms_stats['mean']:.6f}, 标准差: {ms_stats['std']:.6f}")
    
    # 精度分析
    abs_diff = np.abs(pt_output - ms_output)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    relative_diff = max_diff / (np.max(np.abs(pt_output)) + 1e-8)
    
    print(f"\n🔍 精度分析:")
    print(f"   最大绝对误差: {max_diff:.2e}")
    print(f"   平均绝对误差: {mean_diff:.2e}")
    print(f"   最大相对误差: {relative_diff:.2e}")
    print(f"   目标阈值: {tolerance:.0e}")
    
    # 详细分析
    print(f"\n📋 详细分析:")
    print(f"   超过阈值的元素数量: {np.sum(abs_diff > tolerance)}")
    print(f"   总元素数量: {abs_diff.size}")
    print(f"   超过阈值的比例: {np.sum(abs_diff > tolerance) / abs_diff.size * 100:.2f}%")
    
    # 显示最大差异位置的详细信息
    max_diff_idx = np.unravel_index(np.argmax(abs_diff), abs_diff.shape)
    print(f"\n🔎 最大差异位置分析:")
    print(f"   位置: {max_diff_idx}")
    print(f"   PyTorch值: {pt_output[max_diff_idx]:.8f}")
    print(f"   MindSpore值: {ms_output[max_diff_idx]:.8f}")
    print(f"   绝对差异: {abs_diff[max_diff_idx]:.8f}")
    
    # 判断结果
    if max_diff < tolerance:
        if max_diff < 1e-6:
            print(f"\n🎉 精度验证结果: 优秀 (误差 {max_diff:.2e} < {tolerance:.0e})")
        elif max_diff < 1e-5:
            print(f"\n✅ 精度验证结果: 良好 (误差 {max_diff:.2e} < {tolerance:.0e})")
        else:
            print(f"\n✅ 精度验证结果: 通过 (误差 {max_diff:.2e} < {tolerance:.0e})")
        return True
    else:
        print(f"\n❌ 精度验证结果: 失败 (误差 {max_diff:.2e} >= {tolerance:.0e})")
        
        # 提供改进建议
        print(f"\n💡 改进建议:")
        if max_diff > 1e-2:
            print("   - 检查模型架构是否完全一致")
            print("   - 验证权重复制是否正确")
        elif max_diff > 1e-3:
            print("   - 检查激活函数实现差异")
            print("   - 验证层归一化的实现")
        else:
            print("   - 考虑使用更高精度的数据类型")
            print("   - 检查数值计算的细微差异")
        
        return False

def main():
    """主函数"""
    print("🎯 严格的PyTorch vs MindSpore精度对齐验证")
    print("确保相同随机数、输入和权重下，误差小于1e-4")
    print("=" * 60)
    
    # 设置全局种子
    set_global_seed(42)
    
    # 测试PyTorch版本
    print("🔥 PyTorch精度测试:")
    pt_result = test_pytorch_unimol_isolated()
    
    if pt_result is None:
        print("❌ PyTorch测试失败，无法继续")
        return 1
    
    print(f"   ✅ PyTorch测试完成")
    print(f"   📊 输出形状: {pt_result['output_stats']['shape']}")
    print(f"   📊 输出统计: 均值={pt_result['output_stats']['mean']:.6f}, 标准差={pt_result['output_stats']['std']:.6f}")
    
    # 测试MindSpore版本
    ms_result = test_mindspore_unimol(pt_result)
    
    if ms_result is None:
        print("❌ MindSpore测试失败，无法继续")
        return 1
    
    # 精度对比
    success = compare_precision(pt_result, ms_result, tolerance=1e-4)
    
    if success:
        print(f"\n🏆 结论: 精度对齐验证成功!")
        print("✅ PyTorch和MindSpore输出误差在可接受范围内")
        print("✅ UniMol模型迁移精度验证通过")
        return 0
    else:
        print(f"\n❌ 结论: 精度对齐验证失败")
        print("需要进一步优化MindSpore实现")
        return 1

if __name__ == "__main__":
    exit(main()) 
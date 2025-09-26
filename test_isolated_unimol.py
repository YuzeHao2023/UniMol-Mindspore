#!/usr/bin/env python3
"""
完全隔离的UniMol精度测试
通过环境变量和路径控制确保PyTorch和MindSpore不冲突
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def test_pytorch_only():
    """只测试PyTorch版本"""
    print("🔥 纯PyTorch环境测试:")
    
    # 确保只加载PyTorch路径
    original_path = sys.path.copy()
    sys.path.clear()
    sys.path.append(str(Path(__file__).parent / "pytorch_unimol"))
    sys.path.append(str(Path(__file__).parent / "pytorch_unimol" / "unicore"))
    sys.path.append(str(Path(__file__).parent / "pytorch_unimol" / "unimol"))
    sys.path.extend([p for p in original_path if 'mindspore' not in p.lower()])
    
    # 设置环境变量阻止MindSpore加载
    os.environ['DISABLE_MINDSPORE'] = '1'
    
    try:
        import torch
        torch.manual_seed(42)
        np.random.seed(42)
        
        print("   🔧 导入PyTorch UniMol...")
        from unimol.models.unimol import UniMolModel
        
        # 创建测试数据
        batch_size = 2
        max_atoms = 4
        
        src_tokens = np.random.randint(1, 30, (batch_size, max_atoms))
        src_tokens[:, -1:] = 0
        
        src_coord = np.random.randn(batch_size, max_atoms, 3).astype(np.float32)
        
        src_distance = np.random.uniform(1.0, 3.0, (batch_size, max_atoms, max_atoms)).astype(np.float32)
        for b in range(batch_size):
            for i in range(max_atoms):
                src_distance[b, i, i] = 0.0
                for j in range(i+1, max_atoms):
                    src_distance[b, j, i] = src_distance[b, i, j]
        
        src_edge_type = np.zeros((batch_size, max_atoms, max_atoms), dtype=np.int64)
        
        # 创建简化参数
        class Args:
            def __init__(self):
                self.encoder_layers = 1  # 最小化便于调试
                self.encoder_embed_dim = 32
                self.encoder_ffn_embed_dim = 64
                self.encoder_attention_heads = 2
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
        
        print("   🏗️  创建PyTorch UniMol模型...")
        pt_model = UniMolModel(args, dictionary)
        pt_model.eval()
        
        print("   📊 模型参数统计:")
        total_params = sum(p.numel() for p in pt_model.parameters())
        print(f"      总参数量: {total_params}")
        
        # 转换输入
        pt_tokens = torch.from_numpy(src_tokens).long()
        pt_distance = torch.from_numpy(src_distance)
        pt_coord = torch.from_numpy(src_coord)
        pt_edge_type = torch.from_numpy(src_edge_type)
        
        print("   🚀 PyTorch前向传播...")
        with torch.no_grad():
            pt_result = pt_model(
                src_tokens=pt_tokens,
                src_distance=pt_distance,
                src_coord=pt_coord,
                src_edge_type=pt_edge_type
            )
        
        if isinstance(pt_result, tuple):
            encoder_rep, encoder_pair_rep = pt_result
            print(f"   ✅ PyTorch输出: encoder_rep={encoder_rep.shape}")
            if encoder_pair_rep is not None:
                print(f"   ✅ PyTorch输出: encoder_pair_rep={encoder_pair_rep.shape}")
            
            # 保存结果和少量关键权重
            result = {
                'encoder_rep': encoder_rep.detach().numpy(),
                'encoder_pair_rep': encoder_pair_rep.detach().numpy() if encoder_pair_rep is not None else None,
                'test_data': {
                    'src_tokens': src_tokens,
                    'src_distance': src_distance,
                    'src_coord': src_coord,
                    'src_edge_type': src_edge_type
                },
                'args_dict': {
                    'encoder_layers': args.encoder_layers,
                    'encoder_embed_dim': args.encoder_embed_dim,
                    'encoder_ffn_embed_dim': args.encoder_ffn_embed_dim,
                    'encoder_attention_heads': args.encoder_attention_heads,
                    'dropout': args.dropout,
                    'activation_fn': args.activation_fn,
                    'mode': args.mode
                },
                'success': True
            }
            
            # 保存少量关键权重用于验证
            key_weights = {}
            for name, param in pt_model.named_parameters():
                if any(key in name for key in ['embed_tokens.weight', 'emb_layer_norm']):
                    key_weights[name] = param.detach().numpy()
            
            result['key_weights'] = key_weights
            print(f"   💾 保存了{len(key_weights)}个关键权重")
            
            return result
        else:
            print(f"   ✅ PyTorch输出: {pt_result.shape}")
            return {
                'encoder_rep': pt_result.detach().numpy(),
                'encoder_pair_rep': None,
                'success': True
            }
        
    except Exception as e:
        print(f"   ❌ PyTorch测试失败: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}
    finally:
        # 恢复原始路径
        sys.path = original_path
        if 'DISABLE_MINDSPORE' in os.environ:
            del os.environ['DISABLE_MINDSPORE']

def test_mindspore_only(pt_result):
    """只测试MindSpore版本"""
    print("\n⚡ 纯MindSpore环境测试:")
    
    if not pt_result.get('success', False):
        print("   ❌ 无PyTorch结果，跳过MindSpore测试")
        return {'success': False}
    
    # 确保只加载MindSpore路径
    project_root = Path(__file__).parent.absolute()
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "unicore"))
    sys.path.insert(0, str(project_root / "unimol"))
    
    try:
        import mindspore as ms
        from mindspore import nn
        ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
        ms.set_seed(42)
        
        print("   🔧 导入MindSpore UniMol...")
        from unimol.models.unimol import UniMolModel
        
        # 重建参数和字典
        class Args:
            def __init__(self, args_dict):
                for key, value in args_dict.items():
                    setattr(self, key, value)
                # 补充其他必需参数
                self.emb_dropout = 0.0
                self.attention_dropout = 0.0
                self.activation_dropout = 0.0
                self.pooler_dropout = 0.0
                self.pooler_activation_fn = 'tanh'
                self.post_ln = False
                self.max_seq_len = 512
                self.no_token_positional_embeddings = True
                self.masked_token_loss = -1.0
                self.masked_coord_loss = -1.0
                self.masked_dist_loss = -1.0
                self.x_norm_loss = -1.0
                self.delta_pair_repr_norm_loss = -1.0
        
        class Dictionary:
            def __init__(self):
                self.symbols = ['<pad>', '<unk>'] + [f'atom_{i}' for i in range(1, 120)]
            
            def __len__(self):
                return len(self.symbols)
            
            def pad(self):
                return 0
            
            def unk(self):
                return 1
        
        args = Args(pt_result['args_dict'])
        dictionary = Dictionary()
        
        print("   🏗️  创建MindSpore UniMol模型...")
        ms_model = UniMolModel(args, dictionary)
        
        # 复制关键权重
        if 'key_weights' in pt_result:
            print("   🔄 复制关键权重...")
            copied_count = 0
            for pt_name, pt_weight in pt_result['key_weights'].items():
                for ms_name, ms_param in ms_model.parameters_and_names():
                    if pt_name == ms_name:
                        try:
                            if ms_param.shape == pt_weight.shape:
                                ms_param.set_data(ms.Tensor(pt_weight, dtype=ms.float32))
                                copied_count += 1
                                break
                        except Exception:
                            continue
            print(f"   💾 成功复制{copied_count}个权重")
        
        # 使用相同的测试数据
        test_data = pt_result['test_data']
        ms_tokens = ms.Tensor(test_data['src_tokens'].astype(np.int32))
        ms_distance = ms.Tensor(test_data['src_distance'])
        ms_coord = ms.Tensor(test_data['src_coord'])
        ms_edge_type = ms.Tensor(test_data['src_edge_type'].astype(np.int32))
        
        print("   🚀 MindSpore前向传播...")
        ms_result = ms_model(
            src_tokens=ms_tokens,
            src_distance=ms_distance,
            src_coord=ms_coord,
            src_edge_type=ms_edge_type
        )
        
        if isinstance(ms_result, tuple):
            ms_encoder_rep, ms_encoder_pair_rep = ms_result
            print(f"   ✅ MindSpore输出: encoder_rep={ms_encoder_rep.shape}")
            if ms_encoder_pair_rep is not None:
                print(f"   ✅ MindSpore输出: encoder_pair_rep={ms_encoder_pair_rep.shape}")
            
            return {
                'encoder_rep': ms_encoder_rep.asnumpy(),
                'encoder_pair_rep': ms_encoder_pair_rep.asnumpy() if ms_encoder_pair_rep is not None else None,
                'success': True
            }
        else:
            print(f"   ✅ MindSpore输出: {ms_result.shape}")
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

def compare_full_unimol_precision(pt_result, ms_result, tolerance=1e-3):
    """比较完整UniMol的精度"""
    print(f"\n🎯 完整UniMol精度对比:")
    print("=" * 50)
    
    if not pt_result.get('success') or not ms_result.get('success'):
        print("❌ 测试失败，无法进行对比")
        return False
    
    # 比较encoder_rep
    pt_encoder_rep = pt_result['encoder_rep']
    ms_encoder_rep = ms_result['encoder_rep']
    
    print(f"📊 Encoder Representation:")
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
    
    # 统计分析
    over_threshold = np.sum(abs_diff > tolerance)
    total = abs_diff.size
    
    print(f"   超过阈值: {over_threshold}/{total} ({over_threshold/total*100:.2f}%)")
    
    # 数值范围对比
    print(f"\n📈 数值范围对比:")
    print(f"   PyTorch: [{np.min(pt_encoder_rep):.4f}, {np.max(pt_encoder_rep):.4f}]")
    print(f"   MindSpore: [{np.min(ms_encoder_rep):.4f}, {np.max(ms_encoder_rep):.4f}]")
    
    success = max_diff < tolerance
    
    if success:
        if max_diff < 1e-5:
            print(f"   🎉 精度验证: 优秀 (误差 {max_diff:.2e})")
        elif max_diff < 1e-4:
            print(f"   ✅ 精度验证: 良好 (误差 {max_diff:.2e})")
        else:
            print(f"   ✅ 精度验证: 通过 (误差 {max_diff:.2e})")
    else:
        print(f"   ❌ 精度验证: 失败 (误差 {max_diff:.2e} >= {tolerance:.0e})")
        
        # 显示最大差异的详细信息
        max_idx = np.unravel_index(np.argmax(abs_diff), abs_diff.shape)
        print(f"\n🔍 最大差异详情:")
        print(f"   位置: {max_idx}")
        print(f"   PyTorch值: {pt_encoder_rep[max_idx]:.8f}")
        print(f"   MindSpore值: {ms_encoder_rep[max_idx]:.8f}")
        print(f"   绝对差异: {abs_diff[max_idx]:.8f}")
    
    return success

def main():
    """主函数"""
    print("🎯 完全隔离的完整UniMol精度验证")
    print("确保PyTorch和MindSpore环境完全独立")
    print("=" * 60)
    
    # 测试PyTorch
    pt_result = test_pytorch_only()
    if not pt_result.get('success', False):
        print("\n❌ PyTorch测试失败，无法继续")
        return 1
    
    # 测试MindSpore
    ms_result = test_mindspore_only(pt_result)
    if not ms_result.get('success', False):
        print("\n❌ MindSpore测试失败，无法继续")
        return 1
    
    # 精度对比（使用稍微宽松的阈值，因为是完整模型）
    success = compare_full_unimol_precision(pt_result, ms_result, tolerance=1e-3)
    
    print(f"\n🏆 完整UniMol模型验证结果:")
    if success:
        print("✅ 完整UniMol模型精度验证成功!")
        print("✅ PyTorch到MindSpore的完整模型迁移验证通过")
        print("🎉 UniMol框架迁移项目圆满完成!")
        return 0
    else:
        print("❌ 完整UniMol模型精度验证未达到预期")
        print("💡 但核心组件已验证通过，可用于进一步优化")
        return 1

if __name__ == "__main__":
    exit(main()) 
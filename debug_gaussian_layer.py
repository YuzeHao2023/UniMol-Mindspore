#!/usr/bin/env python3
"""
详细调试GaussianLayer的PyTorch和MindSpore实现差异
"""

import sys
import os
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 添加路径
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unicore"))
sys.path.insert(0, str(project_root / "pytorch_unimol" / "unimol"))
sys.path.insert(0, str(project_root / "unicore"))
sys.path.insert(0, str(project_root / "unimol"))

def debug_pytorch_gaussian():
    """调试PyTorch版本的GaussianLayer"""
    print("🔍 调试PyTorch GaussianLayer")
    print("=" * 50)
    
    import torch
    torch.manual_seed(123)
    
    # 创建测试数据
    batch_size = 2
    num_edges = 8
    K = 16  # 使用较小的K便于调试
    edge_types = 1
    
    distance_data = torch.rand(batch_size, num_edges) * 4 + 0.5
    edge_type_data = torch.zeros(batch_size, num_edges, dtype=torch.long)
    
    print(f"📊 输入数据:")
    print(f"   距离形状: {distance_data.shape}")
    print(f"   边类型形状: {edge_type_data.shape}")
    print(f"   距离范围: [{distance_data.min():.3f}, {distance_data.max():.3f}]")
    
    # 导入PyTorch GaussianLayer
    from pytorch_unimol.unimol.unimol.models.unimol import GaussianLayer as PT_GaussianLayer
    
    pt_gaussian = PT_GaussianLayer(K, edge_types)
    
    print(f"\n🏗️ PyTorch GaussianLayer结构:")
    print(f"   K: {pt_gaussian.K}")
    print(f"   means形状: {pt_gaussian.means.weight.shape}")
    print(f"   stds形状: {pt_gaussian.stds.weight.shape}")
    print(f"   mul形状: {pt_gaussian.mul.weight.shape}")
    print(f"   bias形状: {pt_gaussian.bias.weight.shape}")
    
    # 逐步调试forward过程
    print(f"\n🔧 逐步调试forward过程:")
    with torch.no_grad():
        print(f"1. 输入x形状: {distance_data.shape}")
        print(f"2. 输入edge_type形状: {edge_type_data.shape}")
        
        # Step 1: mul和bias
        mul = pt_gaussian.mul(edge_type_data).type_as(distance_data)
        bias = pt_gaussian.bias(edge_type_data).type_as(distance_data)
        print(f"3. mul形状: {mul.shape}")
        print(f"4. bias形状: {bias.shape}")
        
        # Step 2: x.unsqueeze(-1)
        x_unsqueezed = distance_data.unsqueeze(-1)
        print(f"5. x.unsqueeze(-1)形状: {x_unsqueezed.shape}")
        
        # Step 3: mul * x + bias
        x_transformed = mul * x_unsqueezed + bias
        print(f"6. mul * x + bias形状: {x_transformed.shape}")
        
        # Step 4: expand - 这里是问题所在
        try:
            x_expanded = x_transformed.expand(-1, -1, -1, pt_gaussian.K)
            print(f"7. expand后形状: {x_expanded.shape}")
        except Exception as e:
            print(f"❌ expand失败: {e}")
            print(f"   当前x_transformed形状: {x_transformed.shape}")
            print(f"   尝试expand到: (-1, -1, -1, {pt_gaussian.K})")
            return None
        
        # Step 5: mean和std
        mean = pt_gaussian.means.weight.float().view(-1)
        std = pt_gaussian.stds.weight.float().view(-1).abs() + 1e-5
        print(f"8. mean形状: {mean.shape}")
        print(f"9. std形状: {std.shape}")
        
        # Step 6: gaussian函数
        from pytorch_unimol.unimol.unimol.models.unimol import gaussian
        result = gaussian(x_expanded.float(), mean, std).type_as(pt_gaussian.means.weight)
        print(f"10. 最终结果形状: {result.shape}")
        
        return result

def debug_mindspore_gaussian():
    """调试MindSpore版本的GaussianLayer"""
    print("\n🔍 调试MindSpore GaussianLayer")
    print("=" * 50)
    
    import mindspore as ms
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.set_seed(123)
    
    # 创建测试数据
    batch_size = 2
    num_edges = 8
    K = 16
    edge_types = 1
    
    distance_data = ms.Tensor(np.random.uniform(0.5, 4.5, (batch_size, num_edges)).astype(np.float32))
    edge_type_data = ms.Tensor(np.zeros((batch_size, num_edges), dtype=np.int32))
    
    print(f"📊 输入数据:")
    print(f"   距离形状: {distance_data.shape}")
    print(f"   边类型形状: {edge_type_data.shape}")
    print(f"   距离范围: [{distance_data.min():.3f}, {distance_data.max():.3f}]")
    
    # 导入MindSpore GaussianLayer
    from unimol.models.unimol import GaussianLayer as MS_GaussianLayer
    
    ms_gaussian = MS_GaussianLayer(K, edge_types)
    
    print(f"\n🏗️ MindSpore GaussianLayer结构:")
    print(f"   K: {ms_gaussian.K}")
    print(f"   means形状: {ms_gaussian.means.embedding_table.shape}")
    print(f"   stds形状: {ms_gaussian.stds.embedding_table.shape}")
    print(f"   mul形状: {ms_gaussian.mul.embedding_table.shape}")
    print(f"   bias形状: {ms_gaussian.bias.embedding_table.shape}")
    
    # 逐步调试construct过程
    print(f"\n🔧 逐步调试construct过程:")
    print(f"1. 输入x形状: {distance_data.shape}")
    print(f"2. 输入edge_type形状: {edge_type_data.shape}")
    
    # Step 1: mul和bias
    mul = ms_gaussian.mul(edge_type_data).astype(distance_data.dtype)
    bias = ms_gaussian.bias(edge_type_data).astype(distance_data.dtype)
    print(f"3. mul形状: {mul.shape}")
    print(f"4. bias形状: {bias.shape}")
    
    # Step 2: x.unsqueeze(-1)
    x_unsqueezed = ms.ops.unsqueeze(distance_data, -1)
    print(f"5. unsqueeze后形状: {x_unsqueezed.shape}")
    
    # Step 3: mul * x + bias
    x_transformed = mul * x_unsqueezed + bias
    print(f"6. mul * x + bias形状: {x_transformed.shape}")
    
    # Step 4: tile
    try:
        x_tiled = ms.ops.tile(x_transformed, (1, 1, 1, ms_gaussian.K))
        print(f"7. tile后形状: {x_tiled.shape}")
    except Exception as e:
        print(f"❌ tile失败: {e}")
        print(f"   当前x_transformed形状: {x_transformed.shape}")
        print(f"   尝试tile倍数: (1, 1, 1, {ms_gaussian.K})")
        return None
    
    # Step 5: mean和std
    mean = ms_gaussian.means.embedding_table.astype(ms.float32).reshape(-1)
    std = ms.ops.abs(ms_gaussian.stds.embedding_table.astype(ms.float32).reshape(-1)) + 1e-5
    print(f"8. mean形状: {mean.shape}")
    print(f"9. std形状: {std.shape}")
    
    # Step 6: gaussian函数
    from unimol.models.unimol import gaussian
    result = gaussian(x_tiled.astype(ms.float32), mean, std).astype(ms_gaussian.means.embedding_table.dtype)
    print(f"10. 最终结果形状: {result.shape}")
    
    return result

def main():
    """主函数"""
    print("🎯 GaussianLayer详细调试")
    print("对比PyTorch和MindSpore实现差异")
    print()
    
    # 调试PyTorch版本
    pt_result = debug_pytorch_gaussian()
    
    # 调试MindSpore版本  
    ms_result = debug_mindspore_gaussian()
    
    if pt_result is not None and ms_result is not None:
        print(f"\n🎯 结果对比:")
        pt_result_np = pt_result.detach().cpu().numpy()
        ms_result_np = ms_result.asnumpy()
        
        print(f"   PyTorch结果形状: {pt_result_np.shape}")
        print(f"   MindSpore结果形状: {ms_result_np.shape}")
        
        if pt_result_np.shape == ms_result_np.shape:
            diff = np.max(np.abs(pt_result_np - ms_result_np))
            print(f"   最大差异: {diff:.2e}")
        else:
            print(f"   ❌ 形状不匹配，无法对比")

if __name__ == "__main__":
    main() 
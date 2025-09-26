#!/usr/bin/env python3
"""
精度对比工具函数
提供PyTorch和MindSpore模型输出的精度对比功能
"""

import numpy as np
import sys
from pathlib import Path
from typing import Tuple, Dict, Any, Optional, Union, List
import warnings
warnings.filterwarnings('ignore')

def compare_tensors(pt_tensor, ms_tensor, name: str = "tensor", 
                   strict_threshold: float = 1e-6, 
                   high_threshold: float = 1e-4,
                   acceptable_threshold: float = 1e-3) -> Dict[str, Any]:
    """
    比较PyTorch和MindSpore张量的精度
    
    Args:
        pt_tensor: PyTorch张量（numpy格式）
        ms_tensor: MindSpore张量（numpy格式）
        name: 张量名称
        strict_threshold: 严格精度阈值
        high_threshold: 高精度阈值
        acceptable_threshold: 可接受精度阈值
    
    Returns:
        包含比较结果的字典
    """
    # 转换为numpy数组
    if hasattr(pt_tensor, 'detach'):
        pt_np = pt_tensor.detach().cpu().numpy()
    elif hasattr(pt_tensor, 'asnumpy'):
        pt_np = pt_tensor.asnumpy()
    else:
        pt_np = np.array(pt_tensor)
    
    if hasattr(ms_tensor, 'asnumpy'):
        ms_np = ms_tensor.asnumpy()
    elif hasattr(ms_tensor, 'detach'):
        ms_np = ms_tensor.detach().cpu().numpy()
    else:
        ms_np = np.array(ms_tensor)
    
    # 形状检查
    if pt_np.shape != ms_np.shape:
        return {
            'name': name,
            'status': 'FAILED',
            'reason': f'Shape mismatch: PyTorch={pt_np.shape}, MindSpore={ms_np.shape}',
            'max_diff': float('inf'),
            'mean_diff': float('inf'),
            'relative_diff': float('inf')
        }
    
    # 数值比较
    diff = np.abs(pt_np - ms_np)
    max_diff = np.max(diff)
    mean_diff = np.mean(diff)
    
    # 相对误差
    pt_abs = np.abs(pt_np)
    ms_abs = np.abs(ms_np)
    max_abs = np.maximum(pt_abs, ms_abs)
    max_abs = np.where(max_abs == 0, 1, max_abs)  # 避免除零
    relative_diff = np.max(diff / max_abs)
    
    # 判断精度等级
    if max_diff < strict_threshold:
        status = 'EXCELLENT'
        level = '严格精度'
    elif max_diff < high_threshold:
        status = 'GOOD'
        level = '高精度'
    elif max_diff < acceptable_threshold:
        status = 'ACCEPTABLE'
        level = '可接受精度'
    else:
        status = 'FAILED'
        level = '精度不足'
    
    return {
        'name': name,
        'status': status,
        'level': level,
        'max_diff': float(max_diff),
        'mean_diff': float(mean_diff),
        'relative_diff': float(relative_diff),
        'shape': pt_np.shape,
        'pt_stats': {
            'mean': float(np.mean(pt_np)),
            'std': float(np.std(pt_np)),
            'min': float(np.min(pt_np)),
            'max': float(np.max(pt_np))
        },
        'ms_stats': {
            'mean': float(np.mean(ms_np)),
            'std': float(np.std(ms_np)),
            'min': float(np.min(ms_np)),
            'max': float(np.max(ms_np))
        }
    }

def print_comparison_result(result: Dict[str, Any]) -> None:
    """打印比较结果"""
    status_icons = {
        'EXCELLENT': '✅',
        'GOOD': '✅',
        'ACCEPTABLE': '⚠️',
        'FAILED': '❌'
    }
    
    icon = status_icons.get(result['status'], '❓')
    print(f"{icon} {result['name']}: {result['level']}")
    print(f"   最大误差: {result['max_diff']:.2e}")
    print(f"   平均误差: {result['mean_diff']:.2e}")
    print(f"   相对误差: {result['relative_diff']:.2e}")
    print(f"   形状: {result['shape']}")
    
    if result['status'] == 'FAILED':
        if 'reason' in result:
            print(f"   失败原因: {result['reason']}")
    
    print()

def compare_multiple_tensors(pt_outputs: List, ms_outputs: List, 
                           names: List[str]) -> Dict[str, Any]:
    """
    比较多个张量的精度
    
    Args:
        pt_outputs: PyTorch输出列表
        ms_outputs: MindSpore输出列表
        names: 张量名称列表
    
    Returns:
        汇总的比较结果
    """
    if len(pt_outputs) != len(ms_outputs) or len(pt_outputs) != len(names):
        raise ValueError("输出列表和名称列表长度必须相同")
    
    results = []
    for pt_out, ms_out, name in zip(pt_outputs, ms_outputs, names):
        result = compare_tensors(pt_out, ms_out, name)
        results.append(result)
        print_comparison_result(result)
    
    # 汇总统计
    status_counts = {}
    for result in results:
        status = result['status']
        status_counts[status] = status_counts.get(status, 0) + 1
    
    total = len(results)
    passed = status_counts.get('EXCELLENT', 0) + status_counts.get('GOOD', 0) + status_counts.get('ACCEPTABLE', 0)
    failed = status_counts.get('FAILED', 0)
    
    summary = {
        'total': total,
        'passed': passed,
        'failed': failed,
        'pass_rate': passed / total if total > 0 else 0,
        'status_counts': status_counts,
        'results': results
    }
    
    return summary

def print_summary(summary: Dict[str, Any], test_name: str = "精度对比") -> None:
    """打印汇总结果"""
    print("=" * 60)
    print(f"{test_name} - 汇总结果")
    print("=" * 60)
    
    print(f"📊 总体统计:")
    print(f"  总测试数: {summary['total']}")
    print(f"  通过数: {summary['passed']}")
    print(f"  失败数: {summary['failed']}")
    print(f"  通过率: {summary['pass_rate']:.1%}")
    
    print(f"\n📈 详细统计:")
    for status, count in summary['status_counts'].items():
        percentage = count / summary['total'] * 100 if summary['total'] > 0 else 0
        icon = {'EXCELLENT': '🟢', 'GOOD': '🔵', 'ACCEPTABLE': '🟡', 'FAILED': '🔴'}.get(status, '⚪')
        print(f"  {icon} {status}: {count} ({percentage:.1f}%)")
    
    if summary['pass_rate'] >= 0.9:
        print(f"\n🎉 结论: {test_name}通过！精度对齐良好")
    elif summary['pass_rate'] >= 0.7:
        print(f"\n⚠️ 结论: {test_name}基本通过，部分精度需要优化")
    else:
        print(f"\n❌ 结论: {test_name}未通过，需要进一步调试")
    
    print("=" * 60)

def set_random_seed(seed: int = 42) -> None:
    """设置随机种子确保结果可重现"""
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    try:
        import mindspore as ms
        ms.set_seed(seed)
    except ImportError:
        pass

def create_test_data(shape: Tuple[int, ...], 
                    data_type: str = 'normal',
                    seed: int = 42) -> np.ndarray:
    """
    创建测试数据
    
    Args:
        shape: 数据形状
        data_type: 数据类型 ('normal', 'uniform', 'zeros', 'ones', 'random_int')
        seed: 随机种子
    
    Returns:
        测试数据
    """
    set_random_seed(seed)
    
    if data_type == 'normal':
        return np.random.normal(0, 1, shape).astype(np.float32)
    elif data_type == 'uniform':
        return np.random.uniform(-1, 1, shape).astype(np.float32)
    elif data_type == 'zeros':
        return np.zeros(shape, dtype=np.float32)
    elif data_type == 'ones':
        return np.ones(shape, dtype=np.float32)
    elif data_type == 'random_int':
        return np.random.randint(0, 100, shape).astype(np.int32)
    else:
        raise ValueError(f"未支持的数据类型: {data_type}")

def save_comparison_results(results: Dict[str, Any], 
                          filepath: Union[str, Path]) -> None:
    """保存比较结果到文件"""
    import json
    
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # 转换numpy类型为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    results_serializable = convert_numpy_types(results)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(results_serializable, f, indent=2, ensure_ascii=False)
    
    print(f"📁 比较结果已保存到: {filepath}")

def load_comparison_results(filepath: Union[str, Path]) -> Dict[str, Any]:
    """从文件加载比较结果"""
    import json
    
    with open(filepath, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    return results 
#!/usr/bin/env python3
"""
修复MindSpore中masked_fill算子兼容性问题
使用mindspore.ops.where替代masked_fill
"""

import sys
import os
from pathlib import Path

def create_masked_fill_replacement():
    """创建masked_fill的替代实现"""
    replacement_code = '''
def masked_fill_replacement(input_tensor, mask, value):
    """
    使用mindspore.ops.where替代masked_fill
    
    Args:
        input_tensor: 输入张量
        mask: 布尔掩码张量
        value: 填充值
    
    Returns:
        填充后的张量
    """
    import mindspore as ms
    import mindspore.mint as mint
    
    # 确保mask是布尔类型
    if mask.dtype != ms.bool_:
        mask = mask.astype(ms.bool_)
    
    # 确保value是正确的类型和形状
    if isinstance(value, (int, float)):
        fill_value = ms.Tensor(value, dtype=input_tensor.dtype)
    else:
        fill_value = value.astype(input_tensor.dtype)
    
    # 使用where操作: where(condition, x, y) -> condition为True时选择x，否则选择y
    # masked_fill的逻辑是：mask为True的位置填充value，否则保持原值
    result = mint.where(mask, fill_value, input_tensor)
    
    return result
'''
    
    return replacement_code

def apply_masked_fill_fix():
    """应用masked_fill修复到所有相关文件"""
    
    project_root = Path(__file__).parent.absolute()
    
    # 需要修复的文件列表
    files_to_fix = [
        "unimol/unimol/models/transformer_encoder_with_pair.py",
        "unicore/modules/multihead_attention.py",
        "unicore/modules/transformer_encoder.py",
        "unimol/unimol/models/conf_gen.py",
        "unimol/unimol/losses/conf_gen.py",
        "unicore/modules/transformer_decoder.py"
    ]
    
    # 添加替代函数到每个文件
    replacement_func = create_masked_fill_replacement()
    
    for file_path in files_to_fix:
        full_path = project_root / file_path
        if not full_path.exists():
            print(f"⚠️  文件不存在: {file_path}")
            continue
            
        try:
            # 读取原文件
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # 检查是否已经有替代函数
            if 'def masked_fill_replacement(' in content:
                print(f"✅ {file_path} 已包含替代函数")
                continue
            
            # 在文件开头添加替代函数
            lines = content.split('\n')
            
            # 找到import语句后的位置
            insert_pos = 0
            for i, line in enumerate(lines):
                if line.strip().startswith('import ') or line.strip().startswith('from '):
                    insert_pos = i + 1
                elif line.strip() == '' and insert_pos > 0:
                    insert_pos = i + 1
                    break
            
            # 插入替代函数
            lines.insert(insert_pos, replacement_func)
            
            # 替换masked_fill调用
            new_content = '\n'.join(lines)
            new_content = new_content.replace('.masked_fill(', '.masked_fill_replacement(')
            
            # 写回文件
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(new_content)
            
            print(f"✅ 修复完成: {file_path}")
            
        except Exception as e:
            print(f"❌ 修复失败 {file_path}: {e}")

def main():
    """主函数"""
    print("🔧 修复MindSpore masked_fill兼容性问题")
    print("=" * 50)
    
    apply_masked_fill_fix()
    
    print("\n✅ 修复完成！")
    print("💡 现在可以尝试运行模型测试了")

if __name__ == "__main__":
    main() 
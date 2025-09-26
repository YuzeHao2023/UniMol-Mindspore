#!/usr/bin/env python3
"""
运行所有基础模块精度对比测试
"""

import sys
import os
import subprocess
from pathlib import Path
import time

def run_test(test_file, test_name):
    """运行单个测试文件"""
    print(f"\n{'='*60}")
    print(f"🧪 运行测试: {test_name}")
    print(f"📁 文件: {test_file}")
    print('='*60)
    
    start_time = time.time()
    
    try:
        result = subprocess.run([sys.executable, test_file], 
                              capture_output=True, text=True, cwd=".")
        
        end_time = time.time()
        duration = end_time - start_time
        
        print(result.stdout)
        
        if result.stderr:
            print("⚠️  警告信息:")
            print(result.stderr)
        
        success = result.returncode == 0
        
        print(f"\n⏱️  耗时: {duration:.2f}秒")
        print(f"🎯 结果: {'✅ 通过' if success else '❌ 失败'}")
        
        return success
        
    except Exception as e:
        print(f"❌ 测试运行失败: {e}")
        return False

def main():
    """主函数"""
    print("🎯 基础模块精度对比测试套件")
    print("验证PyTorch和MindSpore基础模块的数值精度")
    print()
    
    # 测试配置
    tests = [
        ("01_basic_modules/test_embedding.py", "Embedding层精度验证"),
        ("01_basic_modules/test_layernorm.py", "LayerNorm层精度验证"),
        ("01_basic_modules/test_linear_correct.py", "Linear层精度验证"),
    ]
    
    results = []
    total_start_time = time.time()
    
    # 运行所有测试
    for test_file, test_name in tests:
        if os.path.exists(test_file):
            success = run_test(test_file, test_name)
            results.append((test_name, success))
        else:
            print(f"⚠️  测试文件不存在: {test_file}")
            results.append((test_name, False))
    
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    # 汇总结果
    print("\n" + "🏆" * 80)
    print("基础模块精度验证总结")
    print("🏆" * 80)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    pass_rate = passed / total * 100 if total > 0 else 0
    
    print(f"\n📊 总体统计:")
    print(f"  总测试数: {total}")
    print(f"  通过数: {passed}")
    print(f"  失败数: {total - passed}")
    print(f"  通过率: {pass_rate:.1f}%")
    print(f"  总耗时: {total_duration:.2f}秒")
    
    print(f"\n📋 详细结果:")
    for test_name, success in results:
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {status} {test_name}")
    
    if pass_rate == 100:
        print(f"\n🎉 基础模块精度验证完全成功！")
        print(f"✅ 所有基础模块(Embedding、LayerNorm、Linear)都通过精度验证")
        print(f"✅ PyTorch和MindSpore的基础模块输出高度一致")
        print(f"✅ 可以进入下一阶段：注意力机制模块验证")
        
        # 保存成功标记
        success_file = Path("reports/basic_modules_success.txt")
        success_file.parent.mkdir(exist_ok=True)
        with open(success_file, 'w') as f:
            f.write(f"基础模块精度验证成功\n")
            f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"通过率: {pass_rate:.1f}%\n")
            f.write(f"耗时: {total_duration:.2f}秒\n")
            for test_name, success in results:
                f.write(f"{'✅' if success else '❌'} {test_name}\n")
        
        return 0
    elif pass_rate >= 70:
        print(f"\n⚠️  基础模块验证基本通过")
        print(f"✅ 大部分基础模块通过验证")
        print(f"⚠️  部分模块需要进一步优化")
        return 1
    else:
        print(f"\n❌ 基础模块验证未通过")
        print(f"❌ 需要修复失败的测试后再继续")
        return 2

if __name__ == "__main__":
    exit(main()) 
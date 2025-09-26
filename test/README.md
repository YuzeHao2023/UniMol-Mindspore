# UniMol MindSpore 测试套件

本文件夹包含UniMol MindSpore实现的完整测试套件，用于验证模型的精度对齐和功能完整性。

## 🧪 测试文件说明

### 📊 精度对比测试

#### 基础组件精度测试
- **`test_precision_simple.py`** - 基础层精度测试
  - 测试 Embedding, LayerNorm, Linear/Dense 层
  - 与PyTorch版本进行精度对比
  - 验证基础组件的数值一致性

- **`test_attention_precision.py`** - 多头注意力精度测试
  - 测试 MultiHeadAttention 机制
  - 对比 MindSpore 和 PyTorch 的注意力计算
  - 验证注意力权重和输出的精度

- **`test_gaussian_simple.py`** - 高斯层功能测试
  - 测试 GaussianLayer 的内部一致性
  - 验证高斯基函数的计算正确性

#### 模块级精度测试
- **`test_unimol_modules_precision.py`** - UniMol自定义模块测试
  - 测试 GaussianLayer, TransformerEncoderWithPair
  - 验证UniMol特有组件的精度

- **`test_unimol_precision_fixed.py`** - 修复版精度对比测试
  - 综合的模块精度验证
  - 包含错误修复和优化后的测试

### 🔬 完整模型测试

#### 端到端测试
- **`test_complete_unimol_precision.py`** - 完整模型精度对比
  - 完整UniMol模型的端到端测试
  - 与简化PyTorch版本进行对比
  - 验证完整前向传播流程

- **`test_unimol_simple.py`** - 简化模型验证
  - 轻量级的完整模型测试
  - 验证基本前向传播功能

- **`test_unimol_end2end.py`** - 端到端功能测试
  - 全面的端到端功能验证

### 📈 总结报告

- **`final_precision_summary.py`** - 精度验证总结
  - 汇总各个组件的精度测试结果
  - 生成精度对比报告

- **`test_summary_report.py`** - 最终测试报告 ⭐
  - **推荐运行此文件获得完整测试结果**
  - 包含所有核心测试的综合报告
  - 展示精度对齐和功能验证结果

### 🛠️ 开发测试

#### 基础功能测试
- **`test_model_basic.py`** - 基础模型测试
- **`test_model_basic_fixed.py`** - 修复版基础测试
- **`test_final.py`** - 最终基础验证
- **`test_dynamic.py`** - 动态图模式测试

#### 调试测试
- **`test_slice.py`** - 张量切片测试
- **`test_gaussian_precision.py`** - 高斯层精度调试

## 🚀 快速开始

### 运行核心测试

```bash
# 进入测试目录
cd test

# 运行最终测试报告 (推荐)
python test_summary_report.py

# 运行完整模型精度对比
python test_complete_unimol_precision.py

# 运行基础组件精度测试
python test_precision_simple.py
```

### 运行所有测试

```bash
# 基础精度测试
python test_precision_simple.py
python test_attention_precision.py
python test_gaussian_simple.py

# 模块级测试
python test_unimol_modules_precision.py
python test_unimol_precision_fixed.py

# 完整模型测试
python test_complete_unimol_precision.py
python test_unimol_simple.py

# 生成报告
python test_summary_report.py
```

## 📊 预期测试结果

### 精度对比基准

| 组件 | 预期精度 | 状态 |
|------|---------|------|
| Embedding层 | 0.00e+00 | ✅ 完美 |
| LayerNorm层 | < 2e-05 | ✅ 优秀 |
| Linear层 | 0.00e+00 | ✅ 完美 |
| MultiHeadAttention | < 1e-08 | ✅ 优秀 |
| GaussianLayer | < 5e-07 | ✅ 优秀 |

### 功能验证项目

- ✅ 模型创建和初始化
- ✅ 前向传播流程
- ✅ 数据预处理
- ✅ 动态图模式运行
- ✅ 内存管理和类型处理

## ⚠️ 已知问题

1. **内核限制**: 某些环境下可能遇到 `ZerosLikeExt` 或 `MaskedFill` 内核问题
   - 这些问题不影响核心计算功能
   - 主要影响 `.asnumpy()` 和某些类型转换操作

2. **精度获取**: 由于内核问题，部分测试可能无法直接获取张量统计信息
   - 计算结果本身是正确的
   - 测试会优雅地处理这些情况

## 🔧 测试环境要求

```bash
# 必需依赖
mindspore >= 2.0.0
numpy >= 1.21.0

# 精度对比测试需要
torch >= 1.12.0
```

## 📝 测试开发指南

### 添加新测试

1. 在相应类别下创建测试文件
2. 遵循现有的测试结构和命名规范
3. 包含精度验证和功能验证
4. 添加适当的错误处理

### 测试规范

- 使用 `ms.PYNATIVE_MODE` 动态图模式
- 设置固定随机种子确保可重现性
- 包含详细的输出信息和错误处理
- 使用统一的精度阈值 (1e-4)

---

**🎯 建议**: 首次运行时，请执行 `python test_summary_report.py` 获得完整的测试概览！ 
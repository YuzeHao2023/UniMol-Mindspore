# 🎯 UniMol 精度对齐验证

本目录包含 PyTorch 和 MindSpore 版本 UniMol 的精度对齐验证脚本。

## 📁 目录结构

```
precision_alignment/
├── README.md                    # 本说明文件
├── 01_basic_modules/           # 基础模块精度验证
│   ├── test_embedding.py       # Embedding层精度对比
│   ├── test_layernorm.py       # LayerNorm精度对比
│   ├── test_linear.py          # Linear层精度对比
│   └── test_activation.py      # 激活函数精度对比
├── 02_attention_modules/       # 注意力机制精度验证
│   ├── test_multihead_attention.py  # 多头注意力精度对比
│   └── test_self_attention.py       # 自注意力精度对比
├── 03_transformer_modules/     # Transformer组件精度验证
│   ├── test_encoder_layer.py   # 编码器层精度对比
│   └── test_encoder.py         # 完整编码器精度对比
├── 04_unimol_modules/         # UniMol特定模块精度验证
│   ├── test_gaussian_layer.py  # 高斯层精度对比
│   └── test_pair_encoder.py    # 配对编码器精度对比
├── 05_full_model/             # 完整模型精度验证
│   ├── test_unimol_model.py    # UniMol完整模型精度对比
│   └── test_end_to_end.py      # 端到端精度验证
├── utils/                     # 精度测试工具
│   ├── precision_utils.py      # 精度对比工具函数
│   ├── model_utils.py          # 模型创建工具
│   └── data_utils.py           # 测试数据生成工具
└── reports/                   # 精度测试报告
    ├── basic_modules_report.md
    ├── attention_modules_report.md
    ├── transformer_modules_report.md
    ├── unimol_modules_report.md
    └── full_model_report.md
```

## 🎯 验证策略

### 1. 分层验证
- **基础模块** → **注意力机制** → **Transformer组件** → **UniMol模块** → **完整模型**
- 每层验证通过后再进入下一层，确保问题及时发现和解决

### 2. 精度标准
- **严格精度**：最大误差 < 1e-6（用于基础数学运算）
- **高精度**：最大误差 < 1e-4（用于神经网络层）
- **可接受精度**：最大误差 < 1e-3（用于复杂模型）

### 3. 测试数据
- **固定种子**：确保 PyTorch 和 MindSpore 使用相同的随机初始化
- **多种输入**：不同形状、数据类型和数值范围的测试用例
- **边界情况**：极小值、极大值、零值等特殊情况

## 🚀 使用方法

### 运行单个模块测试
```bash
cd precision_alignment
python 01_basic_modules/test_embedding.py
```

### 运行完整验证流程
```bash
cd precision_alignment
python run_all_tests.py
```

### 生成精度报告
```bash
cd precision_alignment
python generate_report.py
```

## 📊 预期结果

每个测试脚本会输出：
- ✅ 通过：精度在可接受范围内
- ⚠️ 警告：精度略有差异但在容忍范围内
- ❌ 失败：精度差异超出容忍范围，需要进一步调试

## 🔧 调试指南

如果精度验证失败：
1. 检查权重初始化是否一致
2. 验证输入数据是否完全相同
3. 对比中间计算结果
4. 检查数据类型转换
5. 验证操作符实现差异 
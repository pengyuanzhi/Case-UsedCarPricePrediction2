# 二手车价格预测 - 基于 Wide & Deep 神经网络

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 Google Wide & Deep 架构的二手车价格预测系统，结合线性模型的记忆能力和深度神经网络的泛化能力，实现高精度的价格预测。

## 📋 项目概述

本项目实现了完整的机器学习竞赛解决方案，包含：
- 🏗️ **Wide & Deep 神经网络架构**：同时捕捉线性和非线性特征关系
- 🔧 **完整的特征工程管道**：时间特征、交互特征、分类编码、数值标准化
- 🚀 **生产级训练流程**：Early Stopping、Learning Rate Scheduling、模型检查点
- 📊 **K-Fold 集成学习**：提高模型泛化能力
- 🎯 **MAE 优化**：针对竞赛指标优化

## 🎯 性能指标

| 指标 | 说明 |
|------|------|
| **评估指标** | MAE (Mean Absolute Error) |
| **训练数据** | 150,000 条记录 |
| **测试数据** | 50,000 条记录 |
| **特征数量** | 31 列 (15 个匿名特征) |
| **模型参数** | ~100K 参数 |

## 📁 项目结构

```
Case-UsedCarPricePrediction/
├── data/                           # 数据目录
│   ├── used_car_train_20200313.csv
│   └── used_car_testB_20200421.csv
│
├── src/                            # 源代码
│   ├── config.py                   # 配置文件（超参数、路径）
│   ├── data_loader.py              # 数据加载和预处理
│   ├── feature_engineering.py      # 特征工程
│   ├── model.py                    # Wide & Deep 模型定义
│   ├── trainer.py                  # 训练器
│   ├── utils.py                    # 工具函数
│   ├── predict.py                  # 预测脚本
│   └── kfold_trainer.py            # K-Fold 集成训练
│
├── scripts/                        # 脚本
│   ├── train.py                    # 训练脚本
│   ├── train.sh                    # 训练包装器
│   ├── submit.sh                   # 提交包装器
│
├── notebooks/                      # Jupyter notebooks
│   └── analysis.ipynb              # 结果分析和可视化
│
├── outputs/                        # 输出目录
│   ├── models/                     # 保存的模型
│   ├── submissions/                # 提交文件
│   └── logs/                       # 训练日志
│
├── docs/                           # 文档
│   ├── design/
│   │   └── ARCHITECTURE.md         # 系统架构设计
│   └── plans/
│       └── IMPLEMENTATION_PLAN.md  # 实施计划
│
├── requirements.txt                # Python 依赖
├── SETUP.md                        # 环境设置指南
└── README.md                       # 本文件
```

## 🚀 快速开始

### 1. 环境准备

#### 选项 A：使用虚拟环境（推荐）

```bash
# 安装系统依赖
sudo apt update
sudo apt install python3-venv python3-pip -y

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装项目依赖
pip install -r requirements.txt
```

#### 选项 B：使用 Google Colab（推荐用于 GPU 训练）

参考 [SETUP.md](SETUP.md) 中的详细说明。

### 2. 训练模型

```bash
# 激活虚拟环境（如果使用）
source venv/bin/activate

# 运行训练
python scripts/train.py
```

训练过程包括：
- 数据加载和预处理
- 特征工程
- 模型训练（含 Early Stopping）
- 保存最佳模型

### 3. 生成预测

```bash
# 生成提交文件
python src/predict.py
```

提交文件将保存到 `outputs/submissions/submission.csv`。

### 4. （可选）K-Fold 集成训练

```bash
# K-Fold 训练和预测
python src/kfold_trainer.py
```

这将：
- 训练 5 个不同的模型
- 对每个模型进行预测
- 集成预测结果（简单平均）

## 🏗️ 模型架构

### Wide & Deep 架构

```
输入特征 (31个原始特征 + 衍生特征)
    │
    ├─────────────────┬─────────────────┐
    ↓                 ↓                 ↓
Wide路径         Deep路径        Embedding层
    │                 │                 │
    │            [Dense 256]      brand(15维)
    │            [BatchNorm]      model(15维)
    │            [ReLU]           regionCode(20维)
    │            [Dropout 0.3]    bodyType(5维)
    │            [Dense 128]      fuelType(5维)
    │            [BatchNorm]      其他...
    │            [ReLU]
    │            [Dropout 0.2]
    │            [Dense 64]
    │            [ReLU]
    │                 │
    └─────────────────┴─────────────────┐
                  ↓                   Concatenate
                [Dense 32]
                [ReLU]
                [Dropout 0.1]
                [Dense 1]  ← 输出 price
```

### 关键特性

**Wide 路径：**
- 捕捉线性关系
- 记忆高频特征组合
- 特征：bodyType, fuelType, gearbox, power_bin, km_bin

**Deep 路径：**
- 学习复杂的非线性关系
- 泛化能力更强
- Embedding 层 + 全连接层

**特征工程：**
- 时间特征：车龄、月份
- 交互特征：power_per_age, km_per_age
- 分类编码：LabelEncoder
- 数值标准化：StandardScaler

## ⚙️ 配置说明

主要配置在 `src/config.py` 中：

```python
CONFIG = {
    # 训练超参数
    "batch_size": 512,
    "learning_rate": 1e-3,
    "epochs": 100,
    "early_stopping_patience": 10,

    # 模型超参数
    "hidden_dims": [256, 128, 64],
    "dropout_rate": 0.3,
    "use_batch_norm": True,

    # Embedding 维度
    "embed_dim_brand": 15,
    "embed_dim_model": 15,
    # ...
}
```

## 📊 训练和评估

### 训练输出

```
============================================================
二手车价格预测 - 模型训练
============================================================

[1/6] 加载数据...
Train data shape: (150000, 31)
Test data shape: (50000, 31)

[2/6] 数据预处理...

...

Epoch 1/100
--------------------------------------------------
Training: 100%|████████████████| 235/235 [01:23<00:00]
Validating: 100%|██████████████| 59/59 [00:12<00:00]
Train Loss: 1234.5678
Val Loss: 1156.7890
Val MAE: 789.1234
✅ New best model saved! MAE: 789.1234

...
```

### 结果分析

训练完成后，使用 Jupyter notebook 分析结果：

```bash
jupyter notebook notebooks/analysis.ipynb
```

这将生成：
- 学习曲线
- 预测分布
- 优化建议

## 🔧 优化建议

### 超参数调优

在 `src/config.py` 中尝试：
- `learning_rate`: [1e-4, 3e-4, 1e-3, 3e-3]
- `hidden_dims`: [[512, 256, 128], [128, 64, 32]]
- `dropout_rate`: [0.2, 0.3, 0.5]

### 特征工程

在 `src/feature_engineering.py` 中添加：
- 更多交互特征
- 品牌/车型统计特征
- 地区价格特征

### 模型集成

- 使用 K-Fold 训练（`src/kfold_trainer.py`）
- 多个随机种子平均
- 不同架构融合

## 📚 文档

- [系统架构设计](docs/design/ARCHITECTURE.md) - 详细的架构说明
- [实施计划](docs/plans/IMPLEMENTATION_PLAN.md) - 完整的实施步骤
- [环境设置](SETUP.md) - 环境配置指南

## 🛠️ 技术栈

- **Python**: 3.8+
- **PyTorch**: 2.0+
- **NumPy**: 数值计算
- **Pandas**: 数据处理
- **Scikit-learn**: 数据预处理和评估
- **Matplotlib/Seaborn**: 可视化
- **tqdm**: 进度条
- **TensorBoard**: 训练监控（可选）

## 📝 开发历程

本项目采用系统化的开发流程：

1. ✅ 架构设计 (ARCHITECTURE.md)
2. ✅ 实施计划 (IMPLEMENTATION_PLAN.md)
3. ✅ 代码实现（模块化、TDD）
4. ✅ 代码审查（规范审查 + 质量审查）
5. ✅ Git 版本控制

Git 提交历史：
```
d771753 docs: add environment setup guide and script
c03bb27 feat: add trainer module with training loop
152da3a feat: add Wide & Deep model definition
8a8f5a9 fix: improve feature engineering robustness
d216c06 feat: add feature engineering module
...
```

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- Google Wide & Deep 论文
- PyTorch 团队
- 数据竞赛社区

---

**开发时间**: 2026-03-24
**版本**: 1.0.0
**状态**: ✅ 代码完整，待训练验证

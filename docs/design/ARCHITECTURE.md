# 系统架构设计文档

**项目**：二手车价格预测
**方案**：Wide & Deep 神经网络
**版本**：1.0
**日期**：2026-03-24

---

## 1. 项目概述

### 1.1 任务目标
预测二手车交易价格，优化MAE（Mean Absolute Error）指标。

### 1.2 数据规模
- 训练集：150,000条记录
- 测试集B：50,000条记录
- 特征数：31列（15个匿名特征 v_0-v_14）

### 1.3 技术方案
采用 **Wide & Deep 神经网络架构**，结合线性模型（Wide）和深度神经网络（Deep）的优势：
- **Wide路径**：记忆高频特征组合
- **Deep路径**：捕捉特征间的复杂非线性关系
- **融合**：平衡记忆与泛化能力

---

## 2. 系统架构

### 2.1 项目结构

```
Case-UsedCarPricePrediction/
├── data/                          # 数据目录
│   ├── used_car_train_20200313.csv
│   └── used_car_testB_20200421.csv
│
├── src/                           # 源代码
│   ├── __init__.py
│   ├── config.py                  # 配置文件
│   ├── data_loader.py             # 数据加载和预处理
│   ├── feature_engineering.py     # 特征工程
│   ├── model.py                   # Wide & Deep 模型定义
│   ├── trainer.py                 # 训练器
│   ├── utils.py                   # 工具函数
│   └── predict.py                 # 预测脚本
│
├── scripts/                       # 脚本
│   ├── train.sh                   # 训练脚本
│   └── submit.sh                  # 提交脚本
│
├── outputs/                       # 输出目录
│   ├── models/                    # 保存的模型
│   ├── submissions/               # 提交文件
│   └── logs/                      # 训练日志
│
├── notebooks/                     # Jupyter notebooks（可选）
│   └── exploratory_analysis.ipynb
│
├── docs/
│   └── design/
│       └── ARCHITECTURE.md        # 本文档
│
├── README.md
├── CLAUDE.md
└── requirements.txt               # Python依赖
```

### 2.2 数据流

```
原始数据
    ↓
[data_loader.py] 数据加载
    ↓
[feature_engineering.py] 特征工程
    ├── 分类特征处理
    │   ├── brand, model, regionCode → Embedding
    │   ├── bodyType, fuelType, gearbox → One-hot/Embedding
    │   └── notRepairedDamage, seller, offerType → 编码
    │
    ├── 数值特征处理
    │   ├── power, kilometer → 标准化
    │   ├── regDate, creatDate → 时间特征提取
    │   │   └── 车龄、上架时长、月份等
    │   └── v_0~v_14 → 标准化
    │
    └── 特征交叉
        ├── power × bodyType
        ├── kilometer × 车龄
        ├── brand × model
        └── 其他业务逻辑组合
    ↓
分割训练集/验证集 (K-Fold 或 Hold-out)
    ↓
DataLoader/Dataset (PyTorch)
    ↓
[model.py] Wide & Deep 模型
    ↓
[trainer.py] 训练循环
    ↓
模型保存 & 验证
    ↓
[predict.py] 预测 & 生成提交文件
```

---

## 3. 模型架构

### 3.1 特征分组

**Wide路径特征**（线性部分）：
- 基础分类特征：bodyType, fuelType, gearbox, notRepairedDamage, seller, offerType
- 交叉特征：brand × bodyType, fuelType × gearbox, 车龄区间 × kilometer区间
- 离散化特征：power区间, kilometer区间

**Deep路径特征**（非线性部分）：
- 所有分类特征 → Embedding
- 所有数值特征（含时间特征、匿名特征 v_0~v_14）
- 特征交叉后的高维特征

### 3.2 网络结构

```
输入特征 (31个原始特征 + 衍生特征)
    │
    ├─────────────────┬─────────────────┐
    ↓                 ↓                 ↓
Wide路径         Deep路径        Embedding层
    │                 │                 │
    │            [Dense 256]      brand(10维)
    │            [BatchNorm]      model(15维)
    │            [ReLU]           regionCode(20维)
    │            [Dropout 0.3]    bodyType(5维)
    │            [Dense 128]      fuelType(5维)
    │            [BatchNorm]      其他分类特征...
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

### 3.3 关键配置

**Embedding维度**：
- 高基数特征（brand, model, regionCode）：10-20维
- 低基数特征（bodyType, fuelType, gearbox）：4-8维

**激活函数**：ReLU

**损失函数**：MSE (Mean Squared Error)

**优化器**：AdamW (weight_decay=1e-4)

**正则化**：
- Dropout: 0.1-0.3
- BatchNorm: 加速训练
- L2正则化: 1e-4

---

## 4. 训练策略

### 4.1 数据划分

**Hold-out Validation**（快速迭代）：
- 训练集：80% (12万条)
- 验证集：20% (3万条)

**K-Fold Cross Validation**（最终优化）：
- K=5 或 K=7
- 更可靠的评估，充分利用数据

### 4.2 训练超参数

```python
batch_size = 512
learning_rate = 1e-3
epochs = 50-100
early_stopping_patience = 10
weight_decay = 1e-4
```

### 4.3 学习率调度

**选项1**：ReduceLROnPlateau
- 验证loss停滞时降低学习率
- factor=0.5, patience=5

**选项2**：CosineAnnealingLR
- 周期性调整学习率
- T_max=epochs

### 4.4 Early Stopping

- 监控验证集 MAE
- Patience = 10 epochs
- 保存最佳模型

### 4.5 训练流程

```
1. 数据预处理 & 特征工程
2. 划分训练/验证集
3. 创建 DataLoader
4. 初始化模型 & 优化器
5. 训练循环：
   for epoch in epochs:
       - 训练阶段
       - 验证阶段
       - 计算MAE
       - 保存最佳模型
       - early stopping检查
6. 测试集预测
7. 生成提交文件
```

---

## 5. 评估与预测

### 5.1 评估指标

**主要指标**：MAE (Mean Absolute Error)
```python
MAE = mean(|y_pred - y_true|)
```

**辅助指标**：
- MSE (Mean Squared Error) - 训练损失
- RMSE (Root Mean Squared Error)
- R² Score - 模型解释力

### 5.2 验证策略

1. **训练日志**：
   - 每个epoch记录：train_loss, val_loss, val_mae
   - 使用 TensorBoard 或日志文件
   - 绘制学习曲线

2. **错误分析**：
   - 分析预测偏差大的样本
   - 检查系统性偏差（高价/低价车）
   - 可视化预测值 vs 真实值

3. **模型解释**（可选）：
   - SHAP值分析特征重要性
   - Wide路径权重分析

### 5.3 预测流程

```python
# predict.py
1. 加载测试数据
2. 应用相同的特征工程（使用训练集的统计量）
3. 创建测试 DataLoader
4. 加载训练好的最佳模型
5. 批量预测
6. 反标准化（如果使用了标准化）
7. 生成提交文件
```

### 5.4 提交格式

```csv
SaleID,price
150000,687
150001,1250
150002,2580
...
```

### 5.5 提交前检查清单

- [ ] 预测值范围合理（无负数、无异常值）
- [ ] 格式与 sample_submit.csv 一致
- [ ] SaleID 对应正确
- [ ] 文件编码正确（UTF-8）
- [ ] 无缺失值

---

## 6. 优化策略

### 6.1 超参数搜索

**重点调优参数**：
- 学习率：[1e-4, 3e-4, 1e-3, 3e-3]
- Hidden层大小：[64, 128, 256, 512]
- Dropout率：[0.1, 0.2, 0.3, 0.5]
- Embedding维度：[4, 8, 16, 32]

**搜索方法**：
- 网格搜索（小规模）
- 随机搜索（大规模）
- 贝叶斯优化（可选）

### 6.2 特征工程优化

**时间特征**：
- 车龄 = creatDate - regDate
- 注册月份、上架月份（季节性）
- 是否周末上架

**统计特征**：
- 品牌/车型价格统计量
- 地区价格统计量

**交互特征**：
- power / 车龄（年均使用强度）
- kilometer / 车龄（年均行驶里程）

### 6.3 模型集成

**方法1**：多种子平均
- 训练多个不同随机种子的模型
- 预测结果平均

**方法2**：K-Fold集成
- K-Fold训练K个模型
- 预测结果平均

**方法3**：架构融合（可选）
- Wide & Deep + XGBoost
- 简单平均或加权平均

---

## 7. 时间规划

### Day 1 - 基础模型
- ✅ 搭建项目结构
- ✅ 实现基础特征工程
- ✅ 实现简单 Wide & Deep 模型
- ✅ 训练得到第一个 submission

### Day 2 - 优化
- ✅ 分析错误，添加更多特征
- ✅ 调优超参数
- ✅ 尝试 K-Fold 验证
- ✅ 生成改进的 submission

### Day 3 - 集成（可选）
- ✅ 训练多个不同配置的模型
- ✅ 模型融合
- ✅ 最终提交

---

## 8. 技术栈

### 核心依赖
- **Python**: 3.8+
- **PyTorch**: 2.0+
- **NumPy**: 数值计算
- **Pandas**: 数据处理
- **Scikit-learn**: 数据预处理和评估

### 可选依赖
- **TensorBoard**: 训练可视化
- **Jupyter**: 交互式分析
- **SHAP**: 模型解释

---

## 9. 模块职责

### 9.1 config.py
- 集中管理所有超参数
- 路径配置
- 模型配置

### 9.2 data_loader.py
- 数据加载
- 数据清洗
- 训练/验证集划分
- DataLoader创建

### 9.3 feature_engineering.py
- 特征提取
- 特征变换
- 特征交叉
- 标准化/归一化

### 9.4 model.py
- Wide & Deep模型定义
- Embedding层定义
- 前向传播逻辑

### 9.5 trainer.py
- 训练循环
- 验证逻辑
- Early Stopping
- 模型保存/加载
- 日志记录

### 9.6 utils.py
- 工具函数
- 评估指标计算
- 种子设置
- 可视化函数

### 9.7 predict.py
- 模型加载
- 测试集预测
- 提交文件生成

---

## 10. 风险与缓解

### 10.1 过拟合风险
**缓解措施**：
- Dropout正则化
- Early Stopping
- 数据增强
- K-Fold交叉验证

### 10.2 特征泄露风险
**缓解措施**：
- 严格分离训练/验证/测试集
- 特征工程仅使用训练集统计量
- 避免使用未来信息

### 10.3 计算资源限制
**缓解措施**：
- 合理的batch_size
- 梯度累积（模拟大batch）
- 混合精度训练

---

**文档版本**：1.0
**最后更新**：2026-03-24

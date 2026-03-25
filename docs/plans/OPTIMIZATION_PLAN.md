# 优化计划：从MAE 678降到400以下

## 当前状态
- Baseline MAE: 678.87
- 目标 MAE: <400
- 需要: **41%的改进**

## 已实施优化 ✅

### 1. K-Fold集成学习 (进行中)
- **状态**: 正在运行 5-Fold训练
- **预期**: MAE降低 10-15% (678 → 580-610)
- **完成时间**: ~3小时

### 2. 统计特征 ✅
- **新增特征**:
  - brand_price_mean, brand_count, brand_price_std
  - model_price_mean, model_count, model_price_std
  - region_price_mean, region_count, region_price_std
- **预期**: MAE降低 5-10% (678 → 610-644)
- **状态**: 正在训练v2模型

### 3. 模型架构改进 ✅
- **参数量**: 225K → 491K (+118%)
- **深度**: [256,128,64] → [512,256,128,64]
- **Embedding**: 15维 → 30维
- **预期**: MAE降低 5-8% (678 → 624-644)
- **状态**: 正在训练v2模型

## 下一步优化策略

### 策略A: 超参数调优 (优先级：高)
**预期提升**: 5-10%

尝试的超参数组合:
```python
# 配置1: 低学习率 + 高dropout
CONFIG = {
    "learning_rate": 1e-4,
    "dropout_rate": 0.5,
    "hidden_dims": [512, 256, 128],
}

# 配置2: 更深网络 + 更多embedding
CONFIG = {
    "learning_rate": 3e-4,
    "dropout_rate": 0.4,
    "hidden_dims": [1024, 512, 256, 128],
    "embed_dim_brand": 50,
    "embed_dim_model": 50,
}

# 配置3: 大batch size + 更高学习率
CONFIG = {
    "batch_size": 1024,
    "learning_rate": 1e-3,
    "dropout_rate": 0.3,
}
```

### 策略B: 目标编码 (优先级：高)
**预期提升**: 8-12%

将LabelEncoder替换为TargetEncoder：
```python
from category_encoders import TargetEncoder
# brand, model, regionCode使用目标编码
```

### 策略C: 树模型 + NN集成 (优先级：中)
**预期提升**: 10-15%

```python
# 1. 训练LightGBM
import lightgbm as lgb
lgb_model = lgb.LGBMRegressor(
    num_leaves=255,
    learning_rate=0.05,
    n_estimators=1000,
)

# 2. 训练XGBoost
import xgboost as xgb
xgb_model = xgb.XGBRegressor(
    max_depth=10,
    learning_rate=0.05,
    n_estimators=1000,
)

# 3. NN模型
nn_model = WideAndDeepModel(...)

# 4. 加权平均
final_pred = 0.4*lgb_pred + 0.4*xgb_pred + 0.2*nn_pred
```

### 策略D: 更多交互特征 (优先级：中)
**预期提升**: 3-5%

```python
# 添加交互特征
df["power_x_brand"] = df["power"] * df["brand"]
df["age_x_power"] = df["car_age_years"] * df["power"]
df["km_power_ratio"] = df["kilometer"] / (df["power"] + 1)
df["brand_region"] = df["brand"].astype(str) + "_" + df["regionCode"].astype(str)
```

### 策略E: 特征选择 (优先级：低)
**预期提升**: 2-3%

使用feature importance选择top特征：
```python
from lightgbm import LGBMRegressor
temp_model = LGBMRegressor()
temp_model.fit(X_train, y_train)
importance = temp_model.feature_importances_
# 选择top 30特征
```

### 策略F: 模型蒸馏 (优先级：低)
**预期提升**: 2-4%

使用多个大模型的集成作为teacher，训练小student模型。

## 综合优化方案

### 方案1: 快速改进 (预期MAE: ~500)
1. ✅ K-Fold集成 (5-fold)
2. ✅ 统计特征
3. ✅ 更大模型
4. 超参数调优 (配置1)

**时间**: 1天
**预期MAE**: 500-550

### 方案2: 激进改进 (预期MAE: ~420)
1. ✅ K-Fold集成 (5-fold)
2. ✅ 统计特征
3. ✅ 更大模型
4. 目标编码
5. 树模型+NN集成

**时间**: 2天
**预期MAE**: 400-450

### 方案3: 冲击400 (预期MAE: <400)
1. ✅ K-Fold集成 (10-fold)
2. ✅ 统计特征
3. ✅ 更大模型
4. 目标编码
5. 树模型+NN集成 (3个模型)
6. 更深特征工程
7. Stacking集成

**时间**: 3-4天
**预期MAE**: 350-400

## 当前进度

- [x] Baseline训练 (MAE: 692 → Test: 678)
- [ ] K-Fold训练 (进行中...)
- [ ] V2训练 (统计特征+大模型) - 进行中
- [ ] 超参数调优
- [ ] 目标编码
- [ ] 树模型集成
- [ ] 最终提交

## 下一步行动

1. **等待当前训练完成** (2小时)
   - K-Fold 5-fold
   - V2模型（统计特征）

2. **评估结果**
   - 如果MAE < 550: 继续方案1
   - 如果MAE 550-600: 使用方案2
   - 如果MAE > 600: 使用方案3

3. **立即开始准备**
   - 实现目标编码
   - 准备LightGBM/XGBoost训练脚本
   - 设计Stacking框架

---
**创建时间**: 2026-03-24
**当前最佳**: 678.87
**目标**: <400
**所需改进**: 41%

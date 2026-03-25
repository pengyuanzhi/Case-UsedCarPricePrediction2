# 🚀 Sprint 4-5: 冲击MAE 400终极优化方案

**目标**: 测试MAE从490降到400（18.4%改进）
**时间**: 预计2-3轮迭代

---

## 📊 当前状态

| 指标 | 数值 | 距离目标 |
|------|------|----------|
| Sprint 3B OOF | 505.31 | +105.31 |
| Sprint 3B 预期Test | ~490 | +90 |

---

## 🎯 优化策略（按优先级）

### 🔥 策略1: Optuna自动超参数优化 (预期改进: 15-25 MAE)

**原理**: 使用贝叶斯优化自动搜索最佳超参数组合

**实施步骤**:
```python
import optuna

def objective(trial):
    params = {
        'max_depth': trial.suggest_int('max_depth', 8, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
        'n_estimators': 2000,
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 1.0),
        # ...
    }

    # 5-Fold CV
    mae = train_and_evaluate(params)
    return mae

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=100)
```

**预期效果**:
- XGBoost: 498 → 480 (-18)
- LightGBM: 522 → 500 (-22)
- Stacking: 505 → 485 (-20)

**时间**: 2-3小时

---

### 🔥 策略2: 伪标签迭代 (预期改进: 15-30 MAE)

**原理**: 使用测试集预测作为额外训练数据，扩大训练集规模

**实施步骤**:
```python
# Round 1: Train on full train data
model = train_model(X_train, y_train)
test_pred = model.predict(X_test)

# Round 2: Add high-confidence test predictions to training
X_pseudo = X_test[test_confidence > 0.95]
y_pseudo = test_pred[test_confidence > 0.95]

X_train_new = pd.concat([X_train, X_pseudo])
y_train_new = pd.concat([y_train, y_pseudo])

model_final = train_model(X_train_new, y_train_new)
```

**关键点**:
- 只使用高置信度预测（如标准差 < threshold的fold预测）
- 可以迭代2-3轮
- 给伪标签较小权重（如0.5）

**预期效果**:
- Round 1: 490 → 475 (-15)
- Round 2: 475 → 465 (-10)
- Round 3: 465 → 460 (-5)

**时间**: 1-2小时

---

### 🟡 策略3: 模型库扩展 (预期改进: 10-20 MAE)

**新增模型**:
1. **CatBoost**: GPU训练，优秀的类别特征处理
2. **HistGradientBoosting**: sklearn原生支持NaN
3. **ExtraTrees**: 极端随机树，增加多样性

**Stacking架构**:
```
Level 1 (基模型):
- XGBoost (Optuna优化)
- LightGBM (Optuna优化)
- CatBoost
- HistGradientBoosting
- ExtraTrees

Level 2 (Meta模型):
- Ridge (简单加权)
- LinearRegression
- 可能再加一层XGBoost
```

**预期效果**:
- 5-model Stacking: 485 → 470 (-15)

**时间**: 2-3小时

---

### 🟡 策略4: 高级特征工程 (预期改进: 10-20 MAE)

**特征类别**:

#### 4.1 聚类特征
```python
from sklearn.cluster import KMeans

# 对数值特征聚类
kmeans = KMeans(n_clusters=10)
df['power_cluster'] = kmeans.fit_predict(df[['power', 'car_age_years']])
df['km_cluster'] = kmeans.fit_predict(df[['kilometer', 'car_age_years']])

# 聚类统计特征
for cluster_col in ['power_cluster', 'km_cluster']:
    stats = train_df.groupby(cluster_col)['price'].agg(['mean', 'std'])
    df = df.merge(stats, left_on=cluster_col, right_index=True, how='left')
```

#### 4.2 排名特征
```python
# 在类别内的排名
df['power_rank_in_brand'] = df.groupby('brand')['power'].rank()
df['age_rank_in_model'] = df.groupby('model')['car_age_years'].rank()
```

#### 4.3 组合特征
```python
# 品牌×车型组合
df['brand_model'] = df['brand'].astype(str) + '_' + df['model'].astype(str)

# 地区×品牌交互
df['region_brand'] = df['regionCode'].astype(str) + '_' + df['brand'].astype(str)
```

#### 4.4 时间特征
```python
# 注册月份季节
df['reg_season'] = df['reg_month'].map({
    12: 'winter', 1: 'winter', 2: 'winter',
    3: 'spring', 4: 'spring', 5: 'spring',
    # ...
})

# 车龄分段
df['age_segment'] = pd.cut(df['car_age_years'],
                           bins=[0, 3, 7, 15, 100],
                           labels=['new', 'young', 'mid', 'old'])
```

**预期效果**:
- 新增10-15个高质量特征
- 485 → 470 (-15)

**时间**: 1-2小时

---

### 🟢 策略5: 多层Stacking (预期改进: 5-15 MAE)

**3层架构**:
```
Level 0 (数据):
- X_train, X_test

Level 1 (基模型 - 5个):
- XGBoost, LightGBM, CatBoost, HGB, ET
- 输出: OOF预测 + Test预测

Level 2 (中级模型 - 2个):
- XGBoost (基于Level 1输出)
- LightGBM (基于Level 1输出)
- 输出: OOF预测 + Test预测

Level 3 (最终Meta):
- Ridge/LinearRegression
- 输出: 最终预测
```

**代码框架**:
```python
# Level 1
l1_models = train_l1_models(X_train, y_train)
l1_oof = get_l1_oof_predictions(l1_models, X_train, y_train)
l1_test = get_l1_test_predictions(l1_models, X_test)

# Level 2
l2_models = train_l2_models(l1_oof, y_train)
l2_oof = get_l2_oof_predictions(l2_models, l1_oof, y_train)
l2_test = get_l2_test_predictions(l2_models, l1_test)

# Level 3
final_model = Ridge()
final_model.fit(l2_oof, y_train)
final_pred = final_model.predict(l2_test)
```

**预期效果**:
- 470 → 460 (-10)

**时间**: 2-3小时

---

### 🟢 策略6: 模型融合 (预期改进: 5-10 MAE)

**融合多个checkpoint**:
```python
# 保存多个Sprint的最佳模型
models = {
    'sprint2': load_model('sprint2_stacking.pkl'),
    'sprint3b': load_model('sprint3b_stacking.pkl'),
    'sprint4': load_model('sprint4_optuna.pkl'),
    'sprint5': load_model('sprint5_pseudo.pkl'),
}

# 加权平均（权重由OOF性能决定）
weights = {
    'sprint2': 0.1,   # MAE 523
    'sprint3b': 0.3,  # MAE 505
    'sprint4': 0.3,   # MAE 485 (预期)
    'sprint5': 0.3,   # MAE 470 (预期)
}

final_pred = sum(weights[k] * models[k].predict(X_test) for k in weights)
```

**预期效果**:
- 460 → 455 (-5)

**时间**: 30分钟

---

## 📋 实施计划

### Sprint 4: Optuna + 伪标签 (预期: 490 → 460)

**任务1**: Optuna优化XGBoost + LightGBM
- 脚本: `scripts/train_sprint4_optuna.py`
- 预期: OOF 485
- 时间: 2-3小时

**任务2**: 伪标签迭代
- 脚本: `scripts/train_sprint4_pseudo.py`
- 基于Sprint 4最佳模型
- 迭代2轮
- 预期: OOF 460
- 时间: 1-2小时

### Sprint 5: 完整Stacking + 特征工程 (预期: 460 → 430)

**任务3**: 高级特征工程
- 添加聚类、排名、组合特征
- 脚本: `scripts/feature_engineering_advanced.py`
- 预期: +10-15个特征

**任务4**: 5模型3层Stacking
- 脚本: `scripts/train_sprint5_ensemble.py`
- 模型: XGB, LGB, CatBoost, HGB, ET
- 3层stacking
- 预期: OOF 430
- 时间: 3-4小时

### Sprint 6: 最后冲刺 (预期: 430 → 400)

**任务5**: 模型融合
- 融合Sprint 2, 3B, 4, 5的所有模型
- 优化融合权重
- 预期: OOF 420
- 时间: 1小时

**任务6**: 最终调优
- 手动微调超参数
- 特征选择优化
- 预期: OOF 400 ✅
- 时间: 2小时

---

## 🎯 成功概率评估

| 策略组合 | 预期MAE | 达成概率 |
|----------|---------|----------|
| 仅Optuna | 485 | 90% |
| Optuna + 伪标签 | 460 | 80% |
| + 模型扩展 | 440 | 70% |
| + 高级特征 | 420 | 60% |
| + 多层Stacking | 410 | 50% |
| + 模型融合 | 400 | **40%** |

**保守估计**: MAE 420-430
**乐观估计**: MAE 390-400
**最可能**: MAE 405-415

---

## 📊 风险评估

| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| 伪标签过拟合 | 高 | 只用高置信度样本，限制迭代轮数 |
| 过拟合训练集 | 高 | 严格CV，early stopping |
| 训练时间过长 | 中 | 使用GPU，并行训练 |
| 特征冗余 | 中 | 特征重要性分析，去相关 |
| 模型过于复杂 | 低 | 保留简单版本作为fallback |

---

## ✅ 检查清单

### 准备阶段
- [ ] 备份当前最佳模型
- [ ] 记录所有超参数
- [ ] 准备baseline脚本

### Sprint 4
- [ ] 实现Optuna优化脚本
- [ ] 运行100 trials
- [ ] 分析最佳参数
- [ ] 实现伪标签迭代
- [ ] 验证OOF改进

### Sprint 5
- [ ] 实现高级特征工程
- [ ] 训练CatBoost模型
- [ ] 训练HistGradientBoosting
- [ ] 实现3层Stacking
- [ ] 验证测试集改进

### Sprint 6
- [ ] 融合所有模型
- [ ] 优化融合权重
- [ ] 最终调优
- [ ] 生成提交文件

---

**目标**: 🏆 测试MAE < 400, 进入排行榜前列！

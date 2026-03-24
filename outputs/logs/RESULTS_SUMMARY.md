# 训练结果总结

## 模型训练结果

**训练配置:**
- 模型: Wide & Deep Neural Network
- 参数量: 225,963
- 训练数据: 120,000 样本 (80% of 150K)
- 验证数据: 30,000 样本 (20% of 150K)
- 测试数据: 50,000 样本
- 设备: CPU
- 训练时间: ~35分钟

**训练进度:**
- 总轮次: 68 epochs (Early stopping at epoch 68)
- Early stopping patience: 10

**最佳模型性能:**
- **Val MAE: 692.07** ⭐
- Achieved at: Epoch 57
- Val Loss: 2,226,857.78

**性能改进轨迹:**
```
Epoch 1:  MAE = 5,784
Epoch 2:  MAE = 5,085  (↓ 700)
Epoch 5:  MAE = 1,000  (↓ 4,000)
Epoch 10: MAE = 795    (↓ 200)
Epoch 15: MAE = 753    (↓ 42)
Epoch 20: MAE = 740    (↓ 13)
Epoch 30: MAE = 713    (↓ 27)
Epoch 40: MAE = 722    (↑ 9,波动)
Epoch 50: MAE = 710    (↓ 12)
Epoch 57: MAE = 692    (↓ 18) ★ 最佳模型
Epoch 68: MAE = 693    (最终)
```

## 预测结果

**提交文件:**
- 文件路径: `outputs/submissions/submission.csv`
- 预测数量: 50,000
- 价格范围: [82.79, 92,766.49]
- 平均价格: 5,907.92

**提交格式:**
```csv
SaleID,price
200000,1343.1525
200001,1577.5560
...
249999,4431.5405
```

## 训练过程关键事件

1. **修复 Embedding 索引错误** (Epoch 1 失败后修复)
   - 问题: 验证集包含训练集未见的类别
   - 解决: 修改 categorical encoding 逻辑，使用 `unknown_encoded` 值

2. **学习率调整**
   - 使用 ReduceLROnPlateau scheduler
   - Patience = 5, factor = 0.5
   - 自动在 MAE 停滞时降低学习率

3. **Early Stopping**
   - Patience = 10 epochs
   - 在 Epoch 68 触发，停止训练
   - 最佳模型来自 Epoch 57

## 保存的文件

1. **最佳模型**: `outputs/models/best_model.pth`
   - Epoch 57 checkpoint
   - Val MAE: 692.07

2. **特征工程器**: `outputs/models/feature_engineer.pkl`
   - 包含所有 encoders 和 scalers
   - 用于测试集特征工程

3. **训练历史**: `outputs/logs/training_history.json`
   - 包含所有 epoch 的 loss 和 MAE

4. **训练日志**: `outputs/logs/training_output.log`
   - 完整的训练输出

5. **预测日志**: `outputs/logs/prediction_output.log`
   - 预测过程输出

## Git 提交历史

```
a4eda9b fix: use feature engineer cardinality for prediction
59d6e4c fix: handle unseen categories in validation data encoding
f162baf fix: remove verbose parameter from ReduceLROnPlateau
14e9d1d fix: use space separator for CSV reading
7e4bd63 fix: use auto-detected CSV headers
8600308 fix: import TRAIN_DATA_PATH and TEST_DATA_PATH directly
... (17+ commits)
```

## 后续优化建议

1. **K-Fold 集成学习**
   - 使用 `src/kfold_trainer.py` 训练 5 个模型
   - 可能提升 MAE 到 650-670 范围

2. **超参数调优**
   - learning_rate: [1e-4, 3e-4, 1e-3, 3e-3]
   - hidden_dims: [[512, 256, 128], [128, 64, 32]]
   - dropout_rate: [0.2, 0.3, 0.5]
   - embed_dim: 增加到 20-30 维

3. **特征工程**
   - 添加更多交互特征
   - 品牌/车型统计特征
   - 地区价格特征

4. **模型集成**
   - K-Fold 集成
   - 多个随机种子平均
   - 不同架构融合

## 总结

✅ 成功完成 Wide & Deep 模型训练和预测
✅ 最佳验证 MAE: **692.07**
✅ 生成 50,000 条测试集预测
✅ 所有代码和结果已保存

---
**训练日期**: 2026-03-24
**版本**: 1.0.0
**状态**: ✅ 完成

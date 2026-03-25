#!/usr/bin/env python3
"""
XGBoost保守训练 - 减少过拟合
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


def train_conservative_xgboost():
    """训练保守的XGBoost模型"""
    print("=" * 60)
    print("XGBoost 保守训练 - 减少过拟合")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')
    test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ')

    # 2. 基础预处理
    print("\n[2/5] 数据预处理...")
    train_df['notRepairedDamage'] = train_df['notRepairedDamage'].replace('-', 0).astype(float)
    test_df['notRepairedDamage'] = test_df['notRepairedDamage'].replace('-', 0).astype(float)

    # 移除异常价格
    train_df = train_df[train_df['price'] > 0]
    train_df = train_df.dropna(subset=['price'])

    # 3. 简化的特征工程 - 移除统计特征
    print("\n[3/5] 简化特征工程...")

    def extract_features_simple(df):
        df = df.copy()

        # 日期特征
        df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
        df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')
        df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
        df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
        df['car_age_years'] = df['car_age_days'] / 365.25
        df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
        df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())

        # 基础交互特征
        df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
        df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
        df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)

        # 移除统计特征，只保留原始特征

        return df

    train_df = extract_features_simple(train_df)
    test_df = extract_features_simple(test_df)

    # 4. 准备训练数据
    print("\n[4/5] 准备训练数据...")

    # 最小特征集 - 移除统计特征
    feature_cols = [
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType'
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['price']
    X_test = test_df[feature_cols]

    print(f"特征数量: {len(feature_cols)}")

    # 5. 使用K-Fold验证获得更可靠的估计
    print("\n[5/5] K-Fold训练...")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    oof_pred = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    models = []
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\n--- Fold {fold + 1}/5 ---")

        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        # 更保守的参数
        model = XGBRegressor(
            max_depth=6,  # 降低深度
            learning_rate=0.02,  # 降低学习率
            n_estimators=2000,
            min_child_weight=10,  # 增加最小子节点权重
            subsample=0.6,  # 更激进的采样
            colsample_bytree=0.6,  # 更激进的特征采样
            reg_alpha=0.5,  # 增加L1正则
            reg_lambda=1.0,  # 增加L2正则
            random_state=42,
            eval_metric='mae',
            early_stopping_rounds=200,
            tree_method='hist',
        )

        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            verbose=100
        )

        # 预测
        val_pred = model.predict(X_val_fold)
        oof_pred[val_idx] = val_pred

        fold_mae = mean_absolute_error(y_val_fold, val_pred)
        fold_scores.append(fold_mae)
        print(f"Fold {fold + 1} MAE: {fold_mae:.4f}")

        models.append(model)
        test_pred += model.predict(X_test) / 5

    # 整体OOF分数
    oof_mae = mean_absolute_error(y, oof_pred)
    print(f"\n{'='*60}")
    print(f"OOF MAE: {oof_mae:.4f}")
    print(f"Fold MAE: {fold_scores}")
    print(f"平均 Fold MAE: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"{'='*60}")

    # 特征重要性（平均）
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': np.mean([m.feature_importances_ for m in models], axis=0)
    }).sort_values('importance', ascending=False)

    print("\nTop 20 重要特征:")
    print(feature_importance.head(20))

    # 保存提交文件
    print("\n生成测试集预测...")
    test_pred = np.maximum(test_pred, 0)

    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_xgboost_conservative.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return models, oof_mae


if __name__ == '__main__':
    models, mae = train_conservative_xgboost()

    print(f"\n{'='*60}")
    print(f"保守XGBoost OOF MAE: {mae:.4f}")
    print(f"预期测试MAE: OOF + 50-100")
    print(f"{'='*60}")

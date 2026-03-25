#!/usr/bin/env python3
"""
Sprint 3B - 聚焦LightGBM和XGBoost优化
策略：
1. 去除统计特征（防止过拟合）
2. 优化超参数（更深树，更强正则化）
3. Stacking集成
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')


def advanced_feature_engineering(df):
    """高级特征工程（无统计特征）"""
    df = df.copy()

    # 基础时间特征
    df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
    df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')
    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
    df['car_age_years'] = df['car_age_days'] / 365.25
    df['reg_year'] = df['regDate'].dt.year
    df['reg_month'] = df['regDate'].dt.month

    # 填充缺失
    df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
    df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())

    # 交互特征
    df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
    df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
    df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)
    df['power_x_brand'] = df['power'] * df['brand']
    df['age_x_gearbox'] = df['car_age_years'] * df['gearbox']
    df['power_log'] = np.log1p(df['power'])
    df['km_log'] = np.log1p(df['kilometer'])

    # 多项式特征（Sprint 3新增）
    df['power_squared'] = df['power'] ** 2
    df['age_squared'] = df['car_age_years'] ** 2
    df['power_age_interaction'] = df['power'] * df['car_age_years']
    df['power_brand_interaction'] = df['power'] * df['brand'].astype(float)
    df['age_region_interaction'] = df['car_age_years'] * df['regionCode'].astype(float)

    return df


def add_kfold_target_encoding(train_df, test_df, target_col, cat_cols, n_splits=5):
    """K-Fold目标编码"""
    encoded_train = train_df.copy()
    encoded_test = test_df.copy()

    for col in cat_cols:
        encoded_train[f'{col}_te'] = np.zeros(len(train_df))
        global_mean = train_df[target_col].mean()

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        for train_idx, val_idx in kf.split(train_df):
            target_mean = train_df.iloc[train_idx].groupby(col)[target_col].mean()
            encoded_train.iloc[val_idx, encoded_train.columns.get_loc(f'{col}_te')] = \
                train_df.iloc[val_idx][col].map(target_mean).fillna(global_mean)

        target_mean_all = train_df.groupby(col)[target_col].mean()
        encoded_test[f'{col}_te'] = encoded_test[col].map(target_mean_all).fillna(global_mean)

    return encoded_train, encoded_test


def train_sprint3b_model():
    """Sprint 3B优化训练"""
    print("=" * 60)
    print("Sprint 3B: LightGBM+XGBoost深度优化")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')
    test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ')

    train_df['notRepairedDamage'] = train_df['notRepairedDamage'].replace('-', 0).astype(float)
    test_df['notRepairedDamage'] = test_df['notRepairedDamage'].replace('-', 0).astype(float)
    train_df = train_df[(train_df['price'] > 0) & (train_df['price'] < 99999)]

    # 2. Log变换
    print("\n[2/6] Log变换价格...")
    train_df['log_price'] = np.log1p(train_df['price'])

    # 3. 高级特征工程
    print("\n[3/6] 高级特征工程...")
    train_df = advanced_feature_engineering(train_df)
    test_df = advanced_feature_engineering(test_df)

    # 4. 目标编码
    print("\n[4/6] K-Fold目标编码...")
    cat_cols = ['brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox']
    train_df, test_df = add_kfold_target_encoding(
        train_df, test_df, 'log_price', cat_cols, n_splits=5
    )

    # 5. 准备特征
    print("\n[5/6] 准备训练数据...")
    feature_cols = [
        # 基础特征
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        'reg_year', 'reg_month',
        # 交互特征
        'power_x_brand', 'age_x_gearbox', 'power_log', 'km_log',
        # Sprint 3B多项式特征
        'power_squared', 'age_squared', 'power_age_interaction',
        'power_brand_interaction', 'age_region_interaction',
        # 目标编码
        'brand_te', 'model_te', 'regionCode_te', 'bodyType_te', 'fuelType_te', 'gearbox_te',
        # 匿名特征
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['log_price']
    X_test = test_df[feature_cols]

    print(f"  特征数量: {len(feature_cols)}")

    # 6. Stacking训练（优化超参数）
    print("\n[6/6] Stacking训练...")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # 优化的模型配置
    model_configs = {
        'lgb': {
            'model': lgb.LGBMRegressor(
                num_leaves=127,          # 增加叶子数 (63->127)
                max_depth=10,            # 增加深度 (7->10)
                learning_rate=0.02,      # 降低学习率 (0.025->0.02)
                n_estimators=3000,       # 增加树数量 (2000->3000)
                min_child_samples=15,    # 减少最小样本 (20->15)
                subsample=0.8,           # 增加采样 (0.7->0.8)
                colsample_bytree=0.8,    # 增加特征采样 (0.7->0.8)
                reg_alpha=0.5,           # 增加L1正则 (0.3->0.5)
                reg_lambda=0.8,          # 增加L2正则 (0.5->0.8)
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            'name': 'LightGBM (优化版)'
        },
        'xgb': {
            'model': XGBRegressor(
                max_depth=10,            # 增加深度 (7->10)
                learning_rate=0.02,      # 降低学习率 (0.025->0.02)
                n_estimators=3000,       # 增加树数量 (2000->3000)
                min_child_weight=3,      # 减少最小权重 (5->3)
                subsample=0.8,           # 增加采样 (0.7->0.8)
                colsample_bytree=0.8,    # 增加特征采样 (0.7->0.8)
                reg_alpha=0.5,           # 增加L1正则 (0.3->0.5)
                reg_lambda=0.8,          # 增加L2正则 (0.5->0.8)
                random_state=42,
                eval_metric='mae',
                early_stopping_rounds=200,  # 增加耐心 (150->200)
                tree_method='hist',
                verbosity=0,
            ),
            'name': 'XGBoost (优化版)'
        },
    }

    # 训练所有基模型
    oof_preds = {}
    test_preds = {}

    for key, config in model_configs.items():
        print(f"\n训练 {config['name']}...")
        oof_preds[key] = np.zeros(len(X))
        test_preds[key] = np.zeros(len(X_test))
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train_fold = X.iloc[train_idx]
            y_train_fold = y.iloc[train_idx]
            X_val_fold = X.iloc[val_idx]
            y_val_fold = y.iloc[val_idx]

            model = config['model']

            if key == 'lgb':
                model.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    callbacks=[
                        lgb.early_stopping(200, verbose=False),
                        lgb.log_evaluation(period=0)
                    ]
                )
            elif key == 'xgb':
                model.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    verbose=False
                )

            pred = model.predict(X_val_fold)
            test_preds[key] += model.predict(X_test) / 5

            oof_preds[key][val_idx] = pred
            fold_mae = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred))
            fold_scores.append(fold_mae)

            print(f"  Fold {fold+1}/5: {fold_mae:.4f}")

        print(f"  {config['name']} OOF MAE: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    # Stacking集成
    print("\nStacking集成...")

    stack_X = np.column_stack([oof_preds[key] for key in model_configs.keys()])
    stack_X_test = np.column_stack([test_preds[key] for key in model_configs.keys()])

    oof_stack = np.zeros(len(y))
    test_stack = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(stack_X)):
        meta_model = Ridge(alpha=1.0)
        meta_model.fit(stack_X[train_idx], y.iloc[train_idx])
        oof_stack[val_idx] = meta_model.predict(stack_X[val_idx])
        test_stack += meta_model.predict(stack_X_test) / 5

    # 计算MAE
    y_orig = np.expm1(y.values)
    oof_stack_orig = np.expm1(oof_stack)
    oof_mae = mean_absolute_error(y_orig, oof_stack_orig)

    print(f"\n{'='*60}")
    print(f"Final Stacking OOF MAE: {oof_mae:.4f}")
    print(f"Sprint 2 基线: 522.86")
    print(f"改进: {522.86 - oof_mae:.4f}")
    print(f"预期测试MAE: {oof_mae + (508 - 522.86):.0f} (基于Sprint 2误差)")
    print(f"{'='*60}")

    # 保存预测
    test_pred = np.maximum(np.expm1(test_stack), 0)

    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_sprint3b.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return oof_mae


if __name__ == '__main__':
    mae = train_sprint3b_model()

    print(f"\n{'='*60}")
    print(f"Sprint 3B 完成!")
    print(f"OOF MAE: {mae:.4f}")
    print(f"目标: < 520 (预期测试 < 500)")
    print(f"状态: {'✅ 达成' if mae < 520 else '⚠️ 未完全达成'}")
    print(f"{'='*60}")

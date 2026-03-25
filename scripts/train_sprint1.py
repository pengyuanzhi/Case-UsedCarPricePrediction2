#!/usr/bin/env python3
"""
Sprint 1 优化训练 - 目标MAE < 550
改进点:
1. Log变换价格
2. K-Fold目标编码
3. 改进的特征工程
4. 时间特征
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


def add_kfold_target_encoding(train_df, test_df, target_col, cat_cols, n_splits=5):
    """K-Fold目标编码 - 防止数据泄漏"""
    print("\n[K-Fold目标编码]")
    encoded_train = train_df.copy()
    encoded_test = test_df.copy()

    for col in cat_cols:
        print(f"  编码 {col}...")

        # 创建全局均值
        global_mean = train_df[target_col].mean()

        # 为训练集创建编码列
        encoded_train[f'{col}_te'] = np.zeros(len(train_df))

        # K-Fold编码
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        for train_idx, val_idx in kf.split(train_df):
            # 计算fold内的目标均值
            target_mean = train_df.iloc[train_idx].groupby(col)[target_col].mean()
            # 映射到验证集
            encoded_train.iloc[val_idx, encoded_train.columns.get_loc(f'{col}_te')] = \
                train_df.iloc[val_idx][col].map(target_mean).fillna(global_mean)

        # 对测试集，使用全部训练数据编码
        target_mean_all = train_df.groupby(col)[target_col].mean()
        encoded_test[f'{col}_te'] = encoded_test[col].map(target_mean_all).fillna(global_mean)

    return encoded_train, encoded_test


def advanced_feature_engineering(df):
    """高级特征工程"""
    df = df.copy()

    # 1. 日期特征
    df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
    df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')

    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
    df['car_age_years'] = df['car_age_days'] / 365.25

    # 2. 时间特征
    df['reg_year'] = df['regDate'].dt.year
    df['reg_month'] = df['regDate'].dt.month
    df['creat_year'] = df['creatDate'].dt.year

    # 3. 基础交互特征
    df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
    df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
    df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)

    # 4. 高级交互特征
    df['power_x_brand'] = df['power'] * df['brand']
    df['age_x_gearbox'] = df['car_age_years'] * df['gearbox']
    df['power_log'] = np.log1p(df['power'])
    df['km_log'] = np.log1p(df['kilometer'])

    # 5. 填充缺失
    df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
    df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())

    return df


def train_sprint1_model():
    """Sprint 1 训练"""
    print("=" * 60)
    print("Sprint 1 优化训练 - 目标OOF MAE < 550")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')
    test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ')

    train_df['notRepairedDamage'] = train_df['notRepairedDamage'].replace('-', 0).astype(float)
    test_df['notRepairedDamage'] = test_df['notRepairedDamage'].replace('-', 0).astype(float)

    # 移除异常价格
    train_df = train_df[(train_df['price'] > 0) & (train_df['price'] < 99999)]

    # 2. Log变换价格
    print("\n[2/6] Log变换价格...")
    train_df['log_price'] = np.log1p(train_df['price'])
    print(f"  原价格偏度: {train_df['price'].skew():.4f}")
    print(f"  Log价格偏度: {train_df['log_price'].skew():.4f}")

    # 3. 特征工程
    print("\n[3/6] 特征工程...")
    train_df = advanced_feature_engineering(train_df)
    test_df = advanced_feature_engineering(test_df)

    # 4. K-Fold目标编码
    print("\n[4/6] K-Fold目标编码...")
    cat_cols = ['brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox']
    train_df, test_df = add_kfold_target_encoding(
        train_df, test_df, 'log_price', cat_cols, n_splits=5
    )

    # 5. 准备特征
    print("\n[5/6] 准备训练数据...")
    feature_cols = [
        # 原始特征
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        # 时间特征
        'reg_year', 'reg_month', 'creat_year',
        # 交互特征
        'power_x_brand', 'age_x_gearbox', 'power_log', 'km_log',
        # 目标编码特征
        'brand_te', 'model_te', 'regionCode_te', 'bodyType_te', 'fuelType_te', 'gearbox_te',
        # 匿名特征
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['log_price']  # 使用log价格
    X_test = test_df[feature_cols]

    print(f"  特征数量: {len(feature_cols)}")

    # 6. K-Fold训练
    print("\n[6/6] K-Fold训练...")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    oof_pred = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    fold_scores = []
    models = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\n--- Fold {fold + 1}/5 ---")

        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        model = XGBRegressor(
            max_depth=7,
            learning_rate=0.03,
            n_estimators=2000,
            min_child_weight=5,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_alpha=0.3,
            reg_lambda=0.5,
            random_state=42 + fold,
            eval_metric='mae',
            early_stopping_rounds=150,
            tree_method='hist',
        )

        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            verbose=100
        )

        val_pred_log = model.predict(X_val_fold)
        # 转换回原始空间计算MAE
        val_pred = np.expm1(val_pred_log)
        y_val_orig = np.expm1(y_val_fold.values)

        oof_pred[val_idx] = val_pred
        fold_mae = mean_absolute_error(y_val_orig, val_pred)
        fold_scores.append(fold_mae)
        print(f"Fold {fold + 1} MAE (原始空间): {fold_mae:.4f}")

        models.append(model)
        test_pred += np.expm1(model.predict(X_test)) / 5

    # 计算OOF MAE
    y_orig = np.expm1(y.values)
    oof_mae = mean_absolute_error(y_orig, oof_pred)

    print(f"\n{'='*60}")
    print(f"OOF MAE (原始空间): {oof_mae:.4f}")
    print(f"Fold MAE: {fold_scores}")
    print(f"平均 Fold MAE: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
    print(f"{'='*60}")

    # 特征重要性
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': np.mean([m.feature_importances_ for m in models], axis=0)
    }).sort_values('importance', ascending=False)

    print("\nTop 20 重要特征:")
    print(feature_importance.head(20))

    # 保存预测
    print("\n生成测试集预测...")
    test_pred = np.maximum(test_pred, 0)

    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_sprint1.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return models, oof_mae


if __name__ == '__main__':
    models, mae = train_sprint1_model()

    print(f"\n{'='*60}")
    print(f"Sprint 1 完成!")
    print(f"OOF MAE: {mae:.4f}")
    print(f"目标: < 550")
    print(f"状态: {'✅ 达成' if mae < 550 else '❌ 未达成'}")
    print(f"{'='*60}")

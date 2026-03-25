#!/usr/bin/env python3
"""
LightGBM V2训练脚本 - 移除SaleID，优化超参数
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error
import joblib

from config import CONFIG, MODEL_DIR
from utils import set_seed
import warnings
warnings.filterwarnings('ignore')


def train_lightgbm_v2():
    """训练LightGBM模型 V2"""
    print("=" * 60)
    print("LightGBM V2 训练 - 移除SaleID + 优化超参数")
    print("=" * 60)

    set_seed(CONFIG["random_state"])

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

    # 3. 特征工程（增强版）
    print("\n[3/5] 特征工程...")

    def extract_features(df):
        df = df.copy()

        # 日期特征
        df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
        df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')
        df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
        df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
        df['car_age_years'] = df['car_age_days'] / 365.25
        df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
        df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())

        # 交互特征
        df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
        df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
        df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)

        # 统计特征（使用全局统计）
        if 'price' in df.columns:
            # Brand统计
            brand_stats = df.groupby('brand')['price'].agg(['mean', 'count', 'std', 'median'])
            brand_stats.columns = ['brand_price_mean', 'brand_count', 'brand_price_std', 'brand_price_median']
            df = df.merge(brand_stats, left_on='brand', right_index=True, how='left')

            # Model统计
            model_stats = df.groupby('model')['price'].agg(['mean', 'count', 'std', 'median'])
            model_stats.columns = ['model_price_mean', 'model_count', 'model_price_std', 'model_price_median']
            df = df.merge(model_stats, left_on='model', right_index=True, how='left')

            # Region统计
            region_stats = df.groupby('regionCode')['price'].agg(['mean', 'count', 'std', 'median'])
            region_stats.columns = ['region_price_mean', 'region_count', 'region_price_std', 'region_price_median']
            df = df.merge(region_stats, left_on='regionCode', right_index=True, how='left')

            # BodyType统计
            body_stats = df.groupby('bodyType')['price'].agg(['mean', 'count', 'std'])
            body_stats.columns = ['body_price_mean', 'body_count', 'body_price_std']
            df = df.merge(body_stats, left_on='bodyType', right_index=True, how='left')

            # FuelType统计
            fuel_stats = df.groupby('fuelType')['price'].agg(['mean', 'count', 'std'])
            fuel_stats.columns = ['fuel_price_mean', 'fuel_count', 'fuel_price_std']
            df = df.merge(fuel_stats, left_on='fuelType', right_index=True, how='left')

            # Gearbox统计
            gear_stats = df.groupby('gearbox')['price'].agg(['mean', 'count', 'std'])
            gear_stats.columns = ['gear_price_mean', 'gear_count', 'gear_price_std']
            df = df.merge(gear_stats, left_on='gearbox', right_index=True, how='left')
        else:
            # 测试集：使用中位数填充
            for col in ['brand_price_mean', 'brand_count', 'brand_price_std', 'brand_price_median',
                       'model_price_mean', 'model_count', 'model_price_std', 'model_price_median',
                       'region_price_mean', 'region_count', 'region_price_std', 'region_price_median',
                       'body_price_mean', 'body_count', 'body_price_std',
                       'fuel_price_mean', 'fuel_count', 'fuel_price_std',
                       'gear_price_mean', 'gear_count', 'gear_price_std']:
                if col not in df.columns:
                    if 'mean' in col or 'median' in col:
                        df[col] = 5000
                    elif 'std' in col:
                        df[col] = 2000
                    else:  # count
                        df[col] = 100

        # 填充缺失
        stat_cols = [col for col in df.columns if any(x in col for x in ['_price_', '_count', '_std', '_median'])]
        for col in stat_cols:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())

        return df

    train_df = extract_features(train_df)
    test_df = extract_features(test_df)

    # 4. 准备训练数据
    print("\n[4/5] 准备训练数据...")

    # 特征列 - 移除SaleID
    feature_cols = [
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        'brand_price_mean', 'brand_count', 'brand_price_std', 'brand_price_median',
        'model_price_mean', 'model_count', 'model_price_std', 'model_price_median',
        'region_price_mean', 'region_count', 'region_price_std', 'region_price_median',
        'body_price_mean', 'body_count', 'body_price_std',
        'fuel_price_mean', 'fuel_count', 'fuel_price_std',
        'gear_price_mean', 'gear_count', 'gear_price_std'
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['price']
    X_test = test_df[feature_cols]

    # 划分训练/验证集
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"训练集: {X_train.shape}")
    print(f"验证集: {X_val.shape}")
    print(f"测试集: {X_test.shape}")
    print(f"特征数量: {len(feature_cols)}")

    # 5. 训练LightGBM
    print("\n[5/5] 训练LightGBM V2...")

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)

    # 优化超参数 - 防止过拟合
    params = {
        'boosting_type': 'gbdt',
        'objective': 'regression',
        'metric': 'mae',
        'num_leaves': 127,  # 降低从255到127
        'learning_rate': 0.03,  # 降低学习率
        'feature_fraction': 0.7,  # 降低特征采样
        'bagging_fraction': 0.7,  # 降低样本采样
        'bagging_freq': 5,
        'min_data_in_leaf': 20,  # 增加最小叶子节点样本数
        'lambda_l1': 0.1,  # L1正则化
        'lambda_l2': 0.1,  # L2正则化
        'verbose': -1,
        'random_state': 42,
        'n_estimators': 3000,
        'early_stopping_rounds': 150,
    }

    gbm = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_train, lgb_val],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.log_evaluation(period=50),
        ]
    )

    # 评估
    val_pred = gbm.predict(X_val, num_iteration=gbm.best_iteration)
    val_mae = mean_absolute_error(y_val, val_pred)

    print(f"\n✅ LightGBM V2 训练完成!")
    print(f"Best iteration: {gbm.best_iteration}")
    print(f"Val MAE: {val_mae:.4f}")

    # 特征重要性
    importance = gbm.feature_importance()
    feature_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print("\nTop 20 重要特征:")
    print(feature_importance.head(20))

    # 保存模型
    model_path = MODEL_DIR / 'lightgbm_v2_model.pkl'
    joblib.dump(gbm, model_path)
    print(f"\n模型已保存: {model_path}")

    # 生成预测
    print("\n生成测试集预测...")
    test_pred = gbm.predict(X_test, num_iteration=gbm.best_iteration)

    # 确保价格非负
    test_pred = np.maximum(test_pred, 0)

    # 保存提交文件
    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_lightgbm_v2.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return gbm, val_mae


if __name__ == '__main__':
    model, mae = train_lightgbm_v2()

    print(f"\n{'='*60}")
    print(f"LightGBM V2 最终验证 MAE: {mae:.4f}")
    print(f"{'='*60}")

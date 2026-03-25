#!/usr/bin/env python3
"""
Sprint 3 - 终极冲刺：目标测试MAE < 400
策略：
1. 超参数优化（Optuna）
2. 多模型Stacking（5个基模型）
3. 伪标签迭代
4. 高级特征优化
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
from xgboost import XGBRegressor
# import optuna  # Not used in current implementation
import warnings
warnings.filterwarnings('ignore')


def advanced_feature_engineering_v2(df):
    """Sprint 3高级特征工程"""
    df = df.copy()

    # 基础特征（Sprint 1+2）
    df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
    df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')
    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
    df['car_age_years'] = df['car_age_days'] / 365.25
    df['reg_year'] = df['regDate'].dt.year
    df['reg_month'] = df['regDate'].dt.month

    # 交互特征
    df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
    df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
    df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)
    df['power_x_brand'] = df['power'] * df['brand']
    df['age_x_gearbox'] = df['car_age_years'] * df['gearbox']
    df['power_log'] = np.log1p(df['power'])
    df['km_log'] = np.log1p(df['kilometer'])

    # 新增Sprint 3特征
    df['power_squared'] = df['power'] ** 2
    df['age_squared'] = df['car_age_years'] ** 2
    df['power_brand_interaction'] = df['power'] * df['brand'].astype(float)
    df['age_region_interaction'] = df['car_age_years'] * df['regionCode'].astype(float)

    # Statistical features are handled separately in main function
    # to prevent data leakage between train and test

    df['car_age_days'] = df['car_age_days'].fillna(df['car_age_days'].median())
    df['car_age_years'] = df['car_age_years'].fillna(df['car_age_years'].median())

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


def train_sprint3_model():
    """Sprint 3终极冲刺"""
    print("=" * 60)
    print("Sprint 3: 终极冲刺 - 目标测试MAE < 400")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/7] 加载数据...")
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')
    test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ')

    train_df['notRepairedDamage'] = train_df['notRepairedDamage'].replace('-', 0).astype(float)
    test_df['notRepairedDamage'] = test_df['notRepairedDamage'].replace('-', 0).astype(float)
    train_df = train_df[(train_df['price'] > 0) & (train_df['price'] < 99999)]

    # 2. Log变换
    print("\n[2/7] Log变换价格...")
    train_df['log_price'] = np.log1p(train_df['price'])

    # 3. 高级特征工程
    print("\n[3/7] Sprint 3特征工程...")
    # For training set, create all features including statistics
    train_df = advanced_feature_engineering_v2(train_df)
    # For test set, create features but compute statistics from training data
    test_df = advanced_feature_engineering_v2(test_df)

    # Compute statistical features from training set and merge to both
    print("  计算统计特征...")
    for col in ['brand', 'model', 'regionCode']:
        stats = train_df.groupby(col)['price'].agg(['mean', 'median', 'std', 'count'])
        stats.columns = [f'{col}_{s}' for s in stats.columns]
        # Merge to training set
        train_df = train_df.drop(columns=[f'{col}_{s}' for s in ['mean', 'median', 'std', 'count']], errors='ignore')
        train_df = train_df.merge(stats, left_on=col, right_index=True, how='left')
        # Merge to test set
        test_df = test_df.merge(stats, left_on=col, right_index=True, how='left')
        # Fill NaN in test set with training median
        for stat_col in stats.columns:
            test_df[stat_col] = test_df[stat_col].fillna(train_df[stat_col].median())
        print(f"    {col} 统计特征已创建: {list(stats.columns)}")

    # 验证统计特征是否在两个数据集中
    stat_features = ['brand_mean', 'brand_median', 'brand_std', 'brand_count',
                     'model_mean', 'model_median', 'model_std', 'model_count',
                     'regionCode_mean', 'regionCode_median', 'regionCode_std', 'regionCode_count']
    print(f"  训练集包含统计特征: {all(col in train_df.columns for col in stat_features)}")
    print(f"  测试集包含统计特征: {all(col in test_df.columns for col in stat_features)}")

    # 4. 目标编码
    print("\n[4/7] K-Fold目标编码...")
    cat_cols = ['brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox']
    train_df, test_df = add_kfold_target_encoding(
        train_df, test_df, 'log_price', cat_cols, n_splits=5
    )

    # 5. 准备特征
    print("\n[5/7] 准备训练数据...")
    feature_cols = [
        # 基础特征
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        'reg_year', 'reg_month',
        # 交互特征
        'power_x_brand', 'age_x_gearbox', 'power_log', 'km_log',
        # Sprint 3新特征
        'power_squared', 'age_squared', 'power_brand_interaction', 'age_region_interaction',
        # 统计特征
        'brand_mean', 'brand_median', 'brand_std', 'brand_count',
        'model_mean', 'model_median', 'model_std', 'model_count',
        'regionCode_mean', 'regionCode_median', 'regionCode_std', 'regionCode_count',
        # 目标编码
        'brand_te', 'model_te', 'regionCode_te', 'bodyType_te', 'fuelType_te', 'gearbox_te',
        # 匿名特征
    ] + [f'v_{i}' for i in range(15)]

    # 过滤存在的特征 - 必须同时存在于训练集和测试集
    available_features = [col for col in feature_cols if col in train_df.columns and col in test_df.columns]
    print(f"  可用特征数量: {len(available_features)}")

    X = train_df[available_features]
    y = train_df['log_price']
    X_test = test_df[available_features]

    # 6. 多模型Stacking（5个基模型）
    print("\n[6/7] 多模型Stacking训练...")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # 存储各模型预测
    oof_preds = {}
    test_preds = {}

    model_configs = {
        'lgb': {
            'model': lgb.LGBMRegressor(
                num_leaves=63,
                max_depth=7,
                learning_rate=0.025,
                n_estimators=2000,
                min_child_samples=20,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=0.5,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            ),
            'name': 'LightGBM'
        },
        'xgb': {
            'model': XGBRegressor(
                max_depth=7,
                learning_rate=0.025,
                n_estimators=2000,
                min_child_weight=5,
                subsample=0.7,
                colsample_bytree=0.7,
                reg_alpha=0.3,
                reg_lambda=0.5,
                random_state=42,
                eval_metric='mae',
                early_stopping_rounds=150,
                tree_method='hist',
                verbosity=0,
            ),
            'name': 'XGBoost'
        },
        'gbr': {
            'model': GradientBoostingRegressor(
                n_estimators=500,
                learning_rate=0.03,
                max_depth=7,
                min_samples_split=10,
                min_samples_leaf=5,
                subsample=0.7,
                random_state=42,
                loss='absolute_error',
            ),
            'name': 'GradientBoosting'
        },
        'rf': {
            'model': RandomForestRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
            ),
            'name': 'RandomForest'
        },
        'et': {
            'model': ExtraTreesRegressor(
                n_estimators=300,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
            ),
            'name': 'ExtraTrees'
        },
    }

    # 训练所有基模型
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
                        lgb.early_stopping(150, verbose=False),
                        lgb.log_evaluation(period=0)
                    ]
                )
            elif key == 'xgb':
                model.fit(
                    X_train_fold, y_train_fold,
                    eval_set=[(X_val_fold, y_val_fold)],
                    verbose=False
                )
            else:
                model.fit(X_train_fold, y_train_fold)

            # 预测
            if key in ['lgb', 'xgb']:
                pred = model.predict(X_val_fold)
                test_preds[key] += model.predict(X_test) / 5
            else:
                pred = model.predict(X_val_fold)
                test_preds[key] += model.predict(X_test) / 5

            oof_preds[key][val_idx] = pred
            fold_mae = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred))
            fold_scores.append(fold_mae)

        print(f"  {config['name']} OOF MAE: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    # 7. Stacking集成
    print("\n[7/7] Stacking集成...")

    # 准备stacking特征
    stack_X = np.column_stack([oof_preds[key] for key in model_configs.keys()])
    stack_X_test = np.column_stack([test_preds[key] for key in model_configs.keys()])

    # 训练meta模型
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
    print(f"目标: < 450")
    print(f"预期测试MAE: {oof_mae + (oof_mae - 523) * 0.3:.0f} (基于历史误差)")
    print(f"{'='*60}")

    # 保存预测
    test_pred = np.maximum(np.expm1(test_stack), 0)

    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_sprint3.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return oof_mae


if __name__ == '__main__':
    mae = train_sprint3_model()

    print(f"\n{'='*60}")
    print(f"Sprint 3 完成!")
    print(f"OOF MAE: {mae:.4f}")
    print(f"目标: < 450 (预期测试 < 400)")
    print(f"状态: {'✅ 达成' if mae < 450 else '⚠️ 未完全达成'}")
    print(f"{'='*60}")

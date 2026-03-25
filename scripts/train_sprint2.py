#!/usr/bin/env python3
"""
Sprint 2 - 多模型集成优化
目标: 测试MAE < 480
策略: LightGBM + XGBoost + CatBoost Stacking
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
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# 导入Sprint 1的特征工程函数
import sys
sys.path.append(str(Path(__file__).parent))
sys.path.append('scripts')


def advanced_feature_engineering(df):
    """高级特征工程（与Sprint 1相同）"""
    df = df.copy()

    df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
    df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')

    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
    df['car_age_years'] = df['car_age_days'] / 365.25

    df['reg_year'] = df['regDate'].dt.year
    df['reg_month'] = df['regDate'].dt.month

    df['power_per_age'] = df['power'] / (df['car_age_years'] + 1)
    df['km_per_age'] = df['kilometer'] / (df['car_age_years'] + 1)
    df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)

    df['power_x_brand'] = df['power'] * df['brand']
    df['age_x_gearbox'] = df['car_age_years'] * df['gearbox']
    df['power_log'] = np.log1p(df['power'])
    df['km_log'] = np.log1p(df['kilometer'])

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


def train_lightgbm(X_train, y_train, X_val, y_val):
    """训练LightGBM"""
    model = lgb.LGBMRegressor(
        num_leaves=63,
        max_depth=7,
        learning_rate=0.03,
        n_estimators=2000,
        min_child_samples=20,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=0.3,
        reg_lambda=0.5,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(150, verbose=False),
            lgb.log_evaluation(period=0)
        ]
    )
    return model


def train_xgboost(X_train, y_train, X_val, y_val):
    """训练XGBoost"""
    model = XGBRegressor(
        max_depth=7,
        learning_rate=0.03,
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
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    return model


def train_catboost(X_train, y_train, X_val, y_val, cat_features):
    """训练CatBoost"""
    # 转换类别列为整数类型
    X_train = X_train.copy()
    X_val = X_val.copy()

    for col in [X_train.columns[i] for i in cat_features]:
        X_train[col] = X_train[col].astype(int)
        X_val[col] = X_val[col].astype(int)

    model = CatBoostRegressor(
        depth=7,
        learning_rate=0.03,
        iterations=2000,
        l2_leaf_reg=3,
        random_state=42,
        loss_function='MAE',
        eval_metric='MAE',
        early_stopping_rounds=150,
        verbose=False,
        task_type="GPU",
        devices='0:1',
    )

    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        cat_features=cat_features,
        use_best_model=True
    )
    return model


def stacking_ensemble_train():
    """Sprint 2: Stacking集成训练"""
    print("=" * 60)
    print("Sprint 2: Stacking集成训练 - 目标OOF MAE < 480")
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

    # 3. 特征工程
    print("\n[3/7] 特征工程...")
    train_df = advanced_feature_engineering(train_df)
    test_df = advanced_feature_engineering(test_df)

    # 4. 目标编码
    print("\n[4/7] K-Fold目标编码...")
    cat_cols = ['brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox']
    train_df, test_df = add_kfold_target_encoding(
        train_df, test_df, 'log_price', cat_cols, n_splits=5
    )

    # 5. 准备特征
    print("\n[5/7] 准备训练数据...")
    feature_cols = [
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        'reg_year', 'reg_month',
        'power_x_brand', 'age_x_gearbox', 'power_log', 'km_log',
        'brand_te', 'model_te', 'regionCode_te', 'bodyType_te',
        'fuelType_te', 'gearbox_te',
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['log_price']
    X_test = test_df[feature_cols]

    cat_features_idx = [feature_cols.index(col) for col in cat_cols if col in feature_cols]

    print(f"  特征数量: {len(feature_cols)}")

    # 6. 第一层：基模型训练
    print("\n[6/7] 第一层：基模型训练...")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    # 存储第一层预测
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    oof_cat = np.zeros(len(X))

    test_lgb = np.zeros(len(X_test))
    test_xgb = np.zeros(len(X_test))
    test_cat = np.zeros(len(X_test))

    fold_scores_lgb = []
    fold_scores_xgb = []
    fold_scores_cat = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        print(f"\n--- Fold {fold + 1}/5 ---")

        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        # LightGBM
        print("  训练 LightGBM...")
        model_lgb = train_lightgbm(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
        pred_lgb = model_lgb.predict(X_val_fold)
        oof_lgb[val_idx] = pred_lgb
        test_lgb += model_lgb.predict(X_test) / 5
        mae_lgb = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred_lgb))
        fold_scores_lgb.append(mae_lgb)
        print(f"  LightGBM MAE: {mae_lgb:.4f}")

        # XGBoost
        print("  训练 XGBoost...")
        model_xgb = train_xgboost(X_train_fold, y_train_fold, X_val_fold, y_val_fold)
        pred_xgb = model_xgb.predict(X_val_fold)
        oof_xgb[val_idx] = pred_xgb
        test_xgb += model_xgb.predict(X_test) / 5
        mae_xgb = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred_xgb))
        fold_scores_xgb.append(mae_xgb)
        print(f"  XGBoost MAE: {mae_xgb:.4f}")

        # CatBoost
        print("  训练 CatBoost...")
        model_cat = train_catboost(X_train_fold, y_train_fold, X_val_fold, y_val_fold, cat_features_idx)
        pred_cat = model_cat.predict(X_val_fold)
        oof_cat[val_idx] = pred_cat
        test_cat += model_cat.predict(X_test) / 5
        mae_cat = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred_cat))
        fold_scores_cat.append(mae_cat)
        print(f"  CatBoost MAE: {mae_cat:.4f}")

    # 7. 第二层：Stacking
    print("\n[7/7] 第二层：Stacking...")

    # 准备第二层特征
    stack_X = np.column_stack([oof_lgb, oof_xgb, oof_cat])
    stack_X_test = np.column_stack([test_lgb, test_xgb, test_cat])

    # 训练元模型
    oof_stack = np.zeros(len(y))
    test_stack = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(stack_X)):
        meta_model = Ridge(alpha=1.0)
        meta_model.fit(stack_X[train_idx], y.iloc[train_idx])
        oof_stack[val_idx] = meta_model.predict(stack_X[val_idx])
        test_stack += meta_model.predict(stack_X_test) / 5

    # 计算最终MAE
    y_orig = np.expm1(y.values)
    oof_stack_orig = np.expm1(oof_stack)

    oof_mae = mean_absolute_error(y_orig, oof_stack_orig)

    print(f"\n{'='*60}")
    print(f"Stacking集成结果:")
    print(f"  LightGBM OOF MAE: {np.mean(fold_scores_lgb):.4f} ± {np.std(fold_scores_lgb):.4f}")
    print(f"  XGBoost OOF MAE: {np.mean(fold_scores_xgb):.4f} ± {np.std(fold_scores_xgb):.4f}")
    print(f"  CatBoost OOF MAE: {np.mean(fold_scores_cat):.4f} ± {np.std(fold_scores_cat):.4f}")
    print(f"  Stacking OOF MAE: {oof_mae:.4f}")
    print(f"{'='*60}")

    # 保存预测
    test_pred = np.maximum(np.expm1(test_stack), 0)

    submission = pd.DataFrame({
        'SaleID': test_df['SaleID'],
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_sprint2.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")
    print(f"预测数量: {len(submission)}")
    print(f"价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"平均价格: {submission['price'].mean():.2f}")

    return oof_mae


if __name__ == '__main__':
    mae = stacking_ensemble_train()

    print(f"\n{'='*60}")
    print(f"Sprint 2 完成!")
    print(f"OOF MAE: {mae:.4f}")
    print(f"目标: < 480")
    print(f"状态: {'✅ 达成' if mae < 480 else '❌ 未达成'}")
    print(f"{'='*60}")

#!/usr/bin/env python3
"""
Sprint 4A - Optuna自动超参数优化
使用贝叶斯优化自动搜索最佳超参数
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb
from xgboost import XGBRegressor
import optuna
import warnings
warnings.filterwarnings('ignore')

# 设置日志级别
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_and_preprocess_data():
    """加载和预处理数据"""
    print("加载数据...")
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')
    test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ')

    train_df['notRepairedDamage'] = train_df['notRepairedDamage'].replace('-', 0).astype(float)
    test_df['notRepairedDamage'] = test_df['notRepairedDamage'].replace('-', 0).astype(float)
    train_df = train_df[(train_df['price'] > 0) & (train_df['price'] < 99999)]

    # Log变换
    train_df['log_price'] = np.log1p(train_df['price'])

    # 特征工程（复用Sprint 3B）
    train_df = advanced_feature_engineering(train_df)
    test_df = advanced_feature_engineering(test_df)

    # K-Fold目标编码
    cat_cols = ['brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox']
    train_df, test_df = add_kfold_target_encoding(
        train_df, test_df, 'log_price', cat_cols, n_splits=5
    )

    # 准备特征
    feature_cols = [
        'brand', 'model', 'regionCode', 'bodyType', 'fuelType', 'gearbox',
        'power', 'kilometer', 'car_age_days', 'car_age_years',
        'power_per_age', 'km_per_age', 'power_km_ratio',
        'notRepairedDamage', 'seller', 'offerType',
        'reg_year', 'reg_month',
        'power_x_brand', 'age_x_gearbox', 'power_log', 'km_log',
        'power_squared', 'age_squared', 'power_age_interaction',
        'power_brand_interaction', 'age_region_interaction',
        'brand_te', 'model_te', 'regionCode_te', 'bodyType_te', 'fuelType_te', 'gearbox_te',
    ] + [f'v_{i}' for i in range(15)]

    X = train_df[feature_cols]
    y = train_df['log_price']
    X_test = test_df[feature_cols]

    print(f"特征数量: {len(feature_cols)}")
    print(f"训练集: {X.shape}")
    print(f"测试集: {X_test.shape}")

    return X, y, X_test, test_df['SaleID']


def advanced_feature_engineering(df):
    """高级特征工程"""
    df = df.copy()
    df['regDate'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
    df['creatDate'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')
    df['car_age_days'] = (df['creatDate'] - df['regDate']).dt.days
    df.loc[df['car_age_days'] < 0, 'car_age_days'] = 0
    df['car_age_years'] = df['car_age_days'] / 365.25
    df['reg_year'] = df['regDate'].dt.year
    df['reg_month'] = df['regDate'].dt.month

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


def optimize_xgboost(trial, X, y, n_trials=5):
    """优化XGBoost超参数"""
    params = {
        'max_depth': trial.suggest_int('max_depth', 8, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
        'n_estimators': 3000,
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'subsample': trial.suggest_float('subsample', 0.6, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 1.0),
        'random_state': 42,
        'eval_metric': 'mae',
        'early_stopping_rounds': 200,
        'tree_method': 'hist',
        'verbosity': 0,
    }

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        model = XGBRegressor(**params)
        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            verbose=False
        )

        pred = model.predict(X_val_fold)
        oof_preds[val_idx] = pred
        fold_mae = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred))
        fold_scores.append(fold_mae)

    return np.mean(fold_scores)


def optimize_lightgbm(trial, X, y, n_trials=5):
    """优化LightGBM超参数"""
    params = {
        'num_leaves': trial.suggest_int('num_leaves', 63, 255),
        'max_depth': trial.suggest_int('max_depth', 8, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.05, log=True),
        'n_estimators': 3000,
        'min_child_samples': trial.suggest_int('min_child_samples', 10, 30),
        'subsample': trial.suggest_float('subsample', 0.6, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 1.0),
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1,
    }

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train_fold, y_train_fold,
            eval_set=[(X_val_fold, y_val_fold)],
            callbacks=[
                lgb.early_stopping(200, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )

        pred = model.predict(X_val_fold)
        oof_preds[val_idx] = pred
        fold_mae = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred))
        fold_scores.append(fold_mae)

    return np.mean(fold_scores)


def train_final_model(best_params, model_type, X, y, X_test):
    """使用最佳参数训练最终模型"""
    from sklearn.linear_model import Ridge

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train_fold = X.iloc[train_idx]
        y_train_fold = y.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_val_fold = y.iloc[val_idx]

        if model_type == 'xgb':
            model = XGBRegressor(**best_params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                verbose=False
            )
        else:  # lgb
            model = lgb.LGBMRegressor(**best_params)
            model.fit(
                X_train_fold, y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                callbacks=[
                    lgb.early_stopping(200, verbose=False),
                    lgb.log_evaluation(period=0)
                ]
            )

        pred = model.predict(X_val_fold)
        test_preds += model.predict(X_test) / 5
        oof_preds[val_idx] = pred
        fold_mae = mean_absolute_error(np.expm1(y_val_fold), np.expm1(pred))
        fold_scores.append(fold_mae)
        print(f"  Fold {fold+1}/5: {fold_mae:.4f}")

    oof_mae = mean_absolute_error(np.expm1(y), np.expm1(oof_preds))
    print(f"  OOF MAE: {oof_mae:.4f} ± {np.std(fold_scores):.4f}")

    return oof_preds, test_preds, oof_mae


def main():
    print("=" * 70)
    print("Sprint 4A: Optuna自动超参数优化")
    print("=" * 70)

    # 加载数据
    X, y, X_test, sale_ids = load_and_preprocess_data()

    # Optuna优化XGBoost
    print("\n" + "=" * 70)
    print("优化XGBoost超参数...")
    print("=" * 70)

    study_xgb = optuna.create_study(direction='minimize', study_name='xgboost')
    study_xgb.optimize(
        lambda trial: optimize_xgboost(trial, X, y),
        n_trials=50,
        show_progress_bar=True
    )

    print(f"\n✅ XGBoost最佳MAE: {study_xgb.best_value:.4f}")
    print("最佳参数:")
    for key, value in study_xgb.best_params.items():
        print(f"  {key}: {value}")

    # Optuna优化LightGBM
    print("\n" + "=" * 70)
    print("优化LightGBM超参数...")
    print("=" * 70)

    study_lgb = optuna.create_study(direction='minimize', study_name='lightgbm')
    study_lgb.optimize(
        lambda trial: optimize_lightgbm(trial, X, y),
        n_trials=50,
        show_progress_bar=True
    )

    print(f"\n✅ LightGBM最佳MAE: {study_lgb.best_value:.4f}")
    print("最佳参数:")
    for key, value in study_lgb.best_params.items():
        print(f"  {key}: {value}")

    # 训练最佳模型
    print("\n" + "=" * 70)
    print("使用最佳参数训练完整模型...")
    print("=" * 70)

    # 准备最佳参数
    best_xgb_params = {
        'max_depth': study_xgb.best_params['max_depth'],
        'learning_rate': study_xgb.best_params['learning_rate'],
        'n_estimators': 3000,
        'min_child_weight': study_xgb.best_params['min_child_weight'],
        'subsample': study_xgb.best_params['subsample'],
        'colsample_bytree': study_xgb.best_params['colsample_bytree'],
        'reg_alpha': study_xgb.best_params['reg_alpha'],
        'reg_lambda': study_xgb.best_params['reg_lambda'],
        'random_state': 42,
        'eval_metric': 'mae',
        'early_stopping_rounds': 200,
        'tree_method': 'hist',
        'verbosity': 0,
    }

    best_lgb_params = {
        'num_leaves': study_lgb.best_params['num_leaves'],
        'max_depth': study_lgb.best_params['max_depth'],
        'learning_rate': study_lgb.best_params['learning_rate'],
        'n_estimators': 3000,
        'min_child_samples': study_lgb.best_params['min_child_samples'],
        'subsample': study_lgb.best_params['subsample'],
        'colsample_bytree': study_lgb.best_params['colsample_bytree'],
        'reg_alpha': study_lgb.best_params['reg_alpha'],
        'reg_lambda': study_lgb.best_params['reg_lambda'],
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1,
    }

    print("\n训练最佳XGBoost...")
    oof_xgb, test_xgb, mae_xgb = train_final_model(best_xgb_params, 'xgb', X, y, X_test)

    print("\n训练最佳LightGBM...")
    oof_lgb, test_lgb, mae_lgb = train_final_model(best_lgb_params, 'lgb', X, y, X_test)

    # Stacking
    print("\n" + "=" * 70)
    print("Stacking集成...")
    print("=" * 70)

    from sklearn.linear_model import Ridge

    stack_X = np.column_stack([oof_xgb, oof_lgb])
    stack_X_test = np.column_stack([test_xgb, test_lgb])

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_stack = np.zeros(len(y))
    test_stack = np.zeros(len(X_test))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(stack_X)):
        meta_model = Ridge(alpha=1.0)
        meta_model.fit(stack_X[train_idx], y.iloc[train_idx])
        oof_stack[val_idx] = meta_model.predict(stack_X[val_idx])
        test_stack += meta_model.predict(stack_X_test) / 5

    oof_mae = mean_absolute_error(np.expm1(y), np.expm1(oof_stack))

    print(f"\n{'='*70}")
    print(f"Final Results:")
    print(f"  XGBoost OOF MAE: {mae_xgb:.4f}")
    print(f"  LightGBM OOF MAE: {mae_lgb:.4f}")
    print(f"  Stacking OOF MAE: {oof_mae:.4f}")
    print(f"\nSprint 3B 基线: 505.31")
    print(f"改进: {505.31 - oof_mae:.4f}")
    print(f"预期测试MAE: {oof_mae + (490 - 505.31):.0f}")
    print(f"{'='*70}")

    # 保存预测
    test_pred = np.maximum(np.expm1(test_stack), 0)

    submission = pd.DataFrame({
        'SaleID': sale_ids,
        'price': test_pred
    })

    from config import MODEL_DIR
    submission_path = MODEL_DIR.parent / 'submissions' / 'submission_sprint4a.csv'
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ 提交文件已保存: {submission_path}")

    # 保存最佳参数
    import json
    params_path = MODEL_DIR.parent / 'models' / 'sprint4a_best_params.json'
    with open(params_path, 'w') as f:
        json.dump({
            'xgb_params': study_xgb.best_params,
            'lgb_params': study_lgb.best_params,
            'xgb_mae': mae_xgb,
            'lgb_mae': mae_lgb,
            'stacking_mae': oof_mae,
        }, f, indent=2)
    print(f"✅ 最佳参数已保存: {params_path}")

    return oof_mae


if __name__ == '__main__':
    mae = main()

    print(f"\n{'='*70}")
    print(f"Sprint 4A 完成!")
    print(f"OOF MAE: {mae:.4f}")
    print(f"目标: < 485")
    print(f"状态: {'✅ 达成' if mae < 485 else '⚠️ 未完全达成'}")
    print(f"{'='*70}")

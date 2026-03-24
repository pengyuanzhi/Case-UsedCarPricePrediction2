"""
K-Fold 集成训练模块

使用 K-Fold 交叉验证训练多个模型，并集成预测结果以提高模型性能和泛化能力。
"""
import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
from sklearn.model_selection import KFold
from typing import List, Dict
import pickle

from config import CONFIG, DEVICE, MODEL_DIR, SUBMISSION_DIR, LOG_DIR
from data_loader import load_data, basic_preprocessing, CarPriceDataset
from feature_engineering import FeatureEngineer
from model import WideAndDeepModel, get_categorical_cardinality
from trainer import Trainer
from torch.utils.data import DataLoader


def kfold_train(
    train_df: pd.DataFrame,
    n_folds: int = 5,
    random_state: int = 42
) -> List[Dict]:
    """
    K-Fold 训练和集成

    Args:
        train_df: 训练数据
        n_folds: 折数
        random_state: 随机种子

    Returns:
        fold_results: 每一折的结果列表
    """
    print(f"{'='*60}")
    print(f"K-Fold 交叉验证训练 (K={n_folds})")
    print(f"{'='*60}\n")

    # 初始化 K-Fold
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    fold_results = []
    fold_predictions = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{n_folds}")
        print(f"{'='*60}")

        # 划分数据
        train_fold = train_df.iloc[train_idx].reset_index(drop=True)
        val_fold = train_df.iloc[val_idx].reset_index(drop=True)

        print(f"训练集: {len(train_fold)} 样本")
        print(f"验证集: {len(val_fold)} 样本")

        # 特征工程
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.prepare_features(train_fold, fit=True)
        val_features = feature_engineer.prepare_features(val_fold, fit=False)

        train_targets = train_fold["price"].values
        val_targets = val_fold["price"].values

        # 保存该折的特征工程器
        fold_engineer_path = MODEL_DIR / f"feature_engineer_fold{fold+1}.pkl"
        feature_engineer.save(fold_engineer_path)

        # 创建 DataLoader
        train_dataset = CarPriceDataset(train_features, train_targets)
        val_dataset = CarPriceDataset(val_features, val_targets)

        train_loader = DataLoader(
            train_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        # 创建模型
        categorical_cardinality = get_categorical_cardinality(train_fold)
        numerical_dim = train_features["numerical"].shape[1]
        wide_dim = train_features["wide"].shape[1]

        model = WideAndDeepModel(
            categorical_cardinality=categorical_cardinality,
            numerical_dim=numerical_dim,
            wide_dim=wide_dim,
        )

        print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

        # 训练
        trainer = Trainer(model, train_loader, val_loader)
        trainer.train(num_epochs=CONFIG["epochs"])

        # 记录结果
        fold_result = {
            "fold": fold + 1,
            "best_val_mae": trainer.best_val_mae,
            "train_samples": len(train_fold),
            "val_samples": len(val_fold),
        }
        fold_results.append(fold_result)

        print(f"\n✅ Fold {fold + 1} 完成! 最佳 MAE: {trainer.best_val_mae:.4f}")

    # 保存所有折的结果
    results_path = LOG_DIR / "kfold_results.json"
    with open(results_path, "w") as f:
        json.dump(fold_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"K-Fold 训练完成!")
    print(f"{'='*60}")

    # 打印总结
    maes = [r["best_val_mae"] for r in fold_results]
    print(f"\n各折 MAE:")
    for i, mae in enumerate(maes):
        print(f"  Fold {i+1}: {mae:.4f}")

    print(f"\n平均 MAE: {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"最佳 MAE: {min(maes):.4f}")
    print(f"最差 MAE: {max(maes):.4f}")

    return fold_results


def kfold_predict(
    test_df: pd.DataFrame,
    n_folds: int = 5,
    random_state: int = 42
) -> np.ndarray:
    """
    使用 K-Fold 模型集成预测

    Args:
        test_df: 测试数据
        n_folds: 折数
        random_state: 随机种子

    Returns:
        predictions: 集成预测结果
    """
    print(f"\n{'='*60}")
    print(f"K-Fold 集成预测")
    print(f"{'='*60}\n")

    fold_predictions = []

    for fold in range(n_folds):
        print(f"加载 Fold {fold + 1} 模型...")

        # 加载特征工程器
        feature_engineer = FeatureEngineer()
        fold_engineer_path = MODEL_DIR / f"feature_engineer_fold{fold+1}.pkl"

        if not fold_engineer_path.exists():
            print(f"警告: Fold {fold + 1} 特征工程器不存在，跳过")
            continue

        feature_engineer.load(fold_engineer_path)

        # 应用特征工程
        test_features = feature_engineer.prepare_features(test_df, fit=False)

        # 创建测试 DataLoader
        test_dataset = CarPriceDataset(test_features)
        test_loader = DataLoader(
            test_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        # 重建模型（需要训练集信息）
        train_df, _ = load_data()
        train_df = basic_preprocessing(train_df, is_train=True)

        # 使用 KFold 划分获取该折的训练集
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        train_idx, _ = list(kfold.split(train_df))[fold]
        train_fold = train_df.iloc[train_idx].reset_index(drop=True)

        categorical_cardinality = get_categorical_cardinality(train_fold)
        numerical_dim = test_features["numerical"].shape[1]
        wide_dim = test_features["wide"].shape[1]

        model = WideAndDeepModel(
            categorical_cardinality=categorical_cardinality,
            numerical_dim=numerical_dim,
            wide_dim=wide_dim,
        ).to(DEVICE)

        # 加载模型权重
        fold_model_path = MODEL_DIR / f"best_model_fold{fold+1}.pth"
        if fold_model_path.exists():
            checkpoint = torch.load(fold_model_path, map_location=DEVICE)
            model.load_state_dict(checkpoint["model_state_dict"])
            print(f"  ✅ Fold {fold + 1} 模型已加载 (MAE: {checkpoint['metrics']['val_mae']:.4f})")
        else:
            print(f"  ⚠️  Fold {fold + 1} 模型文件不存在，跳过")
            continue

        # 预测
        model.eval()
        predictions = []

        with torch.no_grad():
            for batch in test_loader:
                numerical = batch["numerical"].to(DEVICE)
                categorical = {k: v.to(DEVICE) for k, v in batch["categorical"].items()}
                wide = batch["wide"].to(DEVICE)

                preds = model(categorical, numerical, wide)
                predictions.extend(preds.cpu().numpy().flatten())

        fold_predictions.append(np.array(predictions))

    if not fold_predictions:
        raise ValueError("没有可用的模型进行预测")

    # 集成预测（简单平均）
    final_predictions = np.mean(fold_predictions, axis=0)

    print(f"\n✅ 集成预测完成! 使用了 {len(fold_predictions)} 个模型")

    return final_predictions


def save_kfold_submission(test_df: pd.DataFrame, predictions: np.ndarray):
    """保存 K-Fold 集成预测结果"""
    submission = pd.DataFrame({
        "SaleID": test_df["SaleID"],
        "price": predictions,
    })

    # 确保价格非负
    submission["price"] = submission["price"].clip(lower=0)

    # 保存
    submission_path = SUBMISSION_DIR / "submission_kfold.csv"
    submission.to_csv(submission_path, index=False)

    print(f"\n✅ K-Fold 提交文件已保存: {submission_path}")
    print(f"   预测数量: {len(submission)}")
    print(f"   价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"   平均价格: {submission['price'].mean():.2f}")


if __name__ == "__main__":
    """主函数"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from utils import set_seed

    # 设置随机种子
    set_seed(CONFIG["random_state"])

    # 加载数据
    print("加载数据...")
    train_df, test_df = load_data()
    train_df = basic_preprocessing(train_df, is_train=True)
    test_df = basic_preprocessing(test_df, is_train=False)

    # K-Fold 训练
    fold_results = kfold_train(train_df, n_folds=5)

    # K-Fold 预测
    predictions = kfold_predict(test_df, n_folds=5)

    # 保存提交文件
    save_kfold_submission(test_df, predictions)

    print("\n✅ K-Fold 流程全部完成!")

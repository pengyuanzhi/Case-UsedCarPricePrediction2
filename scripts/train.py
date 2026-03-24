#!/usr/bin/env python3
"""
主训练脚本
"""
import sys
from pathlib import Path

# 添加 src 到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from data_loader import load_data, basic_preprocessing, split_train_val
from feature_engineering import FeatureEngineer
from model import WideAndDeepModel, get_categorical_cardinality
from trainer import Trainer
from config import CONFIG, MODEL_DIR
from utils import set_seed


def main():
    """主训练流程"""
    print("=" * 60)
    print("二手车价格预测 - 模型训练")
    print("=" * 60)

    # 设置随机种子
    set_seed(CONFIG["random_state"])

    # 1. 加载数据
    print("\n[1/6] 加载数据...")
    train_df, test_df = load_data()

    # 2. 数据预处理
    print("\n[2/6] 数据预处理...")
    train_df = basic_preprocessing(train_df, is_train=True)
    test_df = basic_preprocessing(test_df, is_train=False)

    # 3. 划分训练/验证集
    print("\n[3/6] 划分数据集...")
    train_df, val_df = split_train_val(train_df)

    # 4. 特征工程
    print("\n[4/6] 特征工程...")
    feature_engineer = FeatureEngineer()

    print("  - 处理训练集...")
    train_features = feature_engineer.prepare_features(train_df, fit=True, target_col="price")

    print("  - 处理验证集...")
    val_features = feature_engineer.prepare_features(val_df, fit=False, target_col="price")

    # 获取目标值
    train_targets = train_df["price"].values
    val_targets = val_df["price"].values

    # 保存特征工程器
    feature_engineer.save(MODEL_DIR / "feature_engineer.pkl")

    # 5. 创建 DataLoader
    print("\n[5/6] 创建 DataLoader...")
    from data_loader import CarPriceDataset, DataLoader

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

    # 6. 创建模型
    print("\n[6/6] 创建模型...")
    categorical_cardinality = get_categorical_cardinality(train_df)
    numerical_dim = train_features["numerical"].shape[1]
    wide_dim = train_features["wide"].shape[1]

    print(f"  - Numerical dim: {numerical_dim}")
    print(f"  - Wide dim: {wide_dim}")
    print(f"  - Categorical cardinality: {categorical_cardinality}")

    model = WideAndDeepModel(
        categorical_cardinality=categorical_cardinality,
        numerical_dim=numerical_dim,
        wide_dim=wide_dim,
    )

    print(f"  - 模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

    # 7. 训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    trainer = Trainer(model, train_loader, val_loader)
    trainer.train(num_epochs=CONFIG["epochs"])

    print("\n✅ 训练完成！")


if __name__ == "__main__":
    main()

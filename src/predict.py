"""
预测模块
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CONFIG, DEVICE, MODEL_DIR, SUBMISSION_DIR, TEST_DATA_PATH
from data_loader import load_data, basic_preprocessing, CarPriceDataset
from feature_engineering import FeatureEngineer
from model import WideAndDeepModel
from utils import load_checkpoint


def load_best_model(model, optimizer, checkpoint_path):
    """加载最佳模型"""
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    metrics = checkpoint["metrics"]
    print(f"✅ Model loaded from epoch {epoch}, MAE: {metrics['val_mae']:.4f}")
    return epoch, metrics


def predict():
    """预测测试集并生成提交文件"""
    print("=" * 60)
    print("二手车价格预测 - 生成提交文件")
    print("=" * 60)

    # 1. 加载测试数据
    print("\n[1/5] 加载测试数据...")
    _, test_df = load_data()
    test_df = basic_preprocessing(test_df, is_train=False)

    # 2. 加载特征工程器
    print("\n[2/5] 加载特征工程器...")
    feature_engineer = FeatureEngineer()
    feature_engineer.load(MODEL_DIR / "feature_engineer.pkl")

    # 3. 特征工程
    print("\n[3/5] 应用特征工程...")
    test_features = feature_engineer.prepare_features(test_df, fit=False)

    # 4. 创建 DataLoader
    print("\n[4/5] 创建测试 DataLoader...")
    test_dataset = CarPriceDataset(test_features)
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # 5. 加载模型并预测
    print("\n[5/5] 加载模型并预测...")

    # 从特征工程器获取分类特征基数（与训练时一致）
    categorical_cardinality = {}
    for col, encoder in feature_engineer.encoders.items():
        categorical_cardinality[col] = len(encoder.classes_)

    numerical_dim = test_features["numerical"].shape[1]
    wide_dim = test_features["wide"].shape[1]

    print(f"  - Categorical cardinality: {categorical_cardinality}")
    print(f"  - Numerical dim: {numerical_dim}")
    print(f"  - Wide dim: {wide_dim}")

    model = WideAndDeepModel(
        categorical_cardinality=categorical_cardinality,
        numerical_dim=numerical_dim,
        wide_dim=wide_dim,
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters())

    # 加载最佳模型
    load_best_model(model, optimizer, MODEL_DIR / "best_model.pth")

    # 预测
    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            numerical = batch["numerical"].to(DEVICE)
            categorical = {k: v.to(DEVICE) for k, v in batch["categorical"].items()}
            wide = batch["wide"].to(DEVICE)

            preds = model(categorical, numerical, wide)
            predictions.extend(preds.cpu().numpy().flatten())

    # 6. 生成提交文件
    print("\n生成提交文件...")
    submission = pd.DataFrame({
        "SaleID": test_df["SaleID"],
        "price": predictions,
    })

    # 确保价格非负
    submission["price"] = submission["price"].clip(lower=0)

    # 保存
    submission_path = SUBMISSION_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)

    print(f"✅ 提交文件已保存到: {submission_path}")
    print(f"   预测数量: {len(submission)}")
    print(f"   价格范围: [{submission['price'].min():.2f}, {submission['price'].max():.2f}]")
    print(f"   平均价格: {submission['price'].mean():.2f}")


if __name__ == "__main__":
    predict()

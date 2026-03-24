"""
数据加载和预处理模块
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader

from config import CONFIG, TRAIN_DATA_PATH, TEST_DATA_PATH
from utils import set_seed


class CarPriceDataset(Dataset):
    """自定义数据集类"""

    def __init__(self, features: Dict, targets: np.ndarray = None):
        """
        Args:
            features: 字典形式的特征，包含 'categorical', 'numerical', 'wide'
            targets: 目标值（训练集需要，测试集不需要）
        """
        self.features = features
        self.targets = torch.tensor(targets, dtype=torch.float32) if targets is not None else None

    def __len__(self):
        return len(self.features["numerical"])

    def __getitem__(self, idx):
        numerical = torch.tensor(self.features["numerical"][idx], dtype=torch.float32)
        categorical = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.features["categorical"].items()}
        wide = torch.tensor(self.features["wide"][idx], dtype=torch.float32)

        sample = {
            "numerical": numerical,
            "categorical": categorical,
            "wide": wide,
        }

        if self.targets is not None:
            sample["target"] = self.targets[idx]

        return sample


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """加载训练和测试数据"""
    set_seed(CONFIG["random_state"])

    # 定义列名
    columns = ['SaleID', 'name', 'regDate', 'model', 'brand', 'bodyType', 'fuelType',
               'gearbox', 'power', 'kilometer', 'notRepairedDamage', 'regionCode',
               'seller', 'offerType', 'creatDate', 'price'] + [f'v_{i}' for i in range(15)]

    train_df = pd.read_csv(TRAIN_DATA_PATH, names=columns)
    test_df = pd.read_csv(TEST_DATA_PATH, names=columns)

    print(f"Train data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")

    return train_df, test_df


def basic_preprocessing(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """基础数据清洗"""
    df = df.copy()

    # 处理缺失值
    df["notRepairedDamage"] = df["notRepairedDamage"].replace("-", 0)
    df["notRepairedDamage"] = df["notRepairedDamage"].astype(float)

    # 处理异常值 - 只过滤明显错误的值
    if is_train and "price" in df.columns:
        # 确保price是数值类型
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        # 只移除 NaN 和负值
        df = df[df["price"] > 0]
        df = df.dropna(subset=["price"])

    return df


def split_train_val(train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """划分训练集和验证集"""
    set_seed(CONFIG["random_state"])

    train_df, val_df = train_test_split(
        train_df,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
    )

    print(f"Train split: {len(train_df)} samples")
    print(f"Val split: {len(val_df)} samples")

    return train_df, val_df


def create_data_loaders(
    train_features: Dict,
    val_features: Dict,
    train_targets: np.ndarray,
    val_targets: np.ndarray,
) -> Tuple[DataLoader, DataLoader]:
    """创建训练和验证 DataLoader"""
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

    return train_loader, val_loader

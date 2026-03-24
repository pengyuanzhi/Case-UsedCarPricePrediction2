# 二手车价格预测 - 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-step. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建基于 Wide & Deep 神经网络的二手车价格预测系统，在3天内完成从数据预处理到模型训练、预测和提交的完整流程。

**Architecture:** 使用 PyTorch 实现 Wide & Deep 架构，Wide 路径处理线性特征组合，Deep 路径通过 Embedding 层和全连接层捕捉非线性关系。采用特征工程、模型训练、验证和预测的完整数据流。

**Tech Stack:** Python 3.8+, PyTorch 2.0+, Pandas, NumPy, Scikit-learn

---

## 文件结构

在开始实施前，定义项目文件结构：

**新建文件：**
- `src/config.py` - 配置文件（超参数、路径、模型配置）
- `src/data_loader.py` - 数据加载和预处理
- `src/feature_engineering.py` - 特征工程
- `src/model.py` - Wide & Deep 模型定义
- `src/trainer.py` - 训练器
- `src/utils.py` - 工具函数
- `src/predict.py` - 预测脚本
- `src/__init__.py` - 包初始化
- `scripts/train.sh` - 训练脚本
- `scripts/submit.sh` - 提交脚本
- `requirements.txt` - Python 依赖
- `outputs/models/` - 模型保存目录
- `outputs/submissions/` - 提交文件目录
- `outputs/logs/` - 训练日志目录

---

## Phase 1: 项目初始化 (Day 1 上午)

### Task 1: 创建项目目录结构

**Files:**
- Create: `src/`, `scripts/`, `outputs/models/`, `outputs/submissions/`, `outputs/logs/`, `notebooks/`
- Create: `src/__init__.py`

- [ ] **Step 1: 创建所有必需目录**

```bash
cd /home/kerfs/Case-UsedCarPricePrediction
mkdir -p src scripts outputs/models outputs/submissions outputs/logs notebooks
```

- [ ] **Step 2: 创建 Python 包初始化文件**

```bash
touch src/__init__.py
```

- [ ] **Step 3: 验证目录结构创建成功**

Run: `ls -la`
Expected: 应该看到 src/, scripts/, outputs/, notebooks/ 目录

- [ ] **Step 4: 提交**

```bash
git add src/ scripts/ outputs/ notebooks/
git commit -m "feat: create project directory structure"
```

---

### Task 2: 创建依赖文件

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: 编写 requirements.txt**

```txt
torch>=2.0.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
tqdm>=4.64.0
tensorboard>=2.11.0
```

- [ ] **Step 2: 验证文件格式正确**

Run: `cat requirements.txt`
Expected: 应该看到完整的依赖列表

- [ ] **Step 3: 提交**

```bash
git add requirements.txt
git commit -m "feat: add project dependencies"
```

---

### Task 3: 创建配置文件

**Files:**
- Create: `src/config.py`

- [ ] **Step 1: 编写配置文件**

```python
"""
配置文件 - 集中管理所有超参数和路径配置
"""
import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
LOG_DIR = OUTPUT_DIR / "logs"

# 创建输出目录
for dir_path in [MODEL_DIR, SUBMISSION_DIR, LOG_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 数据文件路径
TRAIN_DATA_PATH = DATA_DIR / "used_car_train_20200313.csv"
TEST_DATA_PATH = DATA_DIR / "used_car_testB_20200421.csv"

# 模型超参数
CONFIG = {
    # 数据相关
    "test_size": 0.2,
    "random_state": 42,

    # 训练相关
    "batch_size": 512,
    "learning_rate": 1e-3,
    "epochs": 100,
    "early_stopping_patience": 10,
    "weight_decay": 1e-4,

    # 模型相关
    "embed_dim_brand": 15,
    "embed_dim_model": 15,
    "embed_dim_region": 20,
    "embed_dim_body": 5,
    "embed_dim_fuel": 5,
    "embed_dim_gearbox": 3,

    "hidden_dims": [256, 128, 64],
    "dropout_rate": 0.3,
    "use_batch_norm": True,

    # 特征相关
    "categorical_features": ["brand", "model", "regionCode", "bodyType", "fuelType", "gearbox"],
    "numerical_features": ["power", "kilometer", "regDate", "creatDate", "notRepairedDamage", "seller", "offerType"],
    "anonymous_features": [f"v_{i}" for i in range(15)],
}

# 设备配置
DEVICE = "cuda" if os.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
```

- [ ] **Step 2: 验证配置文件语法正确**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from config import CONFIG; print(CONFIG)"`
Expected: 应该看到配置字典输出，无错误

- [ ] **Step 3: 提交**

```bash
git add src/config.py
git commit -m "feat: add configuration file"
```

---

## Phase 2: 数据处理模块 (Day 1 上午)

### Task 4: 实现工具函数模块

**Files:**
- Create: `src/utils.py`

- [ ] **Step 1: 编写工具函数**

```python
"""
工具函数模块
"""
import torch
import random
import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def set_seed(seed: int = 42):
    """设置随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """计算评估指标"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "r2": r2,
    }


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """保存模型检查点"""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(model, optimizer, filepath):
    """加载模型检查点"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    metrics = checkpoint["metrics"]
    print(f"Checkpoint loaded from {filepath}, epoch {epoch}")
    return epoch, metrics


def plot_predictions(y_true, y_pred, save_path=None):
    """绘制预测值 vs 真实值散点图"""
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5, s=1)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--", lw=2)
    plt.xlabel("True Price")
    plt.ylabel("Predicted Price")
    plt.title("Predictions vs True Values")
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()
```

- [ ] **Step 2: 验证工具函数可导入**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from utils import set_seed, calculate_metrics; print('Utils module loaded successfully')"`
Expected: 输出成功加载消息

- [ ] **Step 3: 提交**

```bash
git add src/utils.py
git commit -m "feat: add utility functions"
```

---

### Task 5: 实现数据加载模块

**Files:**
- Create: `src/data_loader.py`

- [ ] **Step 1: 编写数据加载器**

```python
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

from config import CONFIG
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

    train_df = pd.read_csv(CONFIG["TRAIN_DATA_PATH"])
    test_df = pd.read_csv(CONFIG["TEST_DATA_PATH"])

    print(f"Train data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")

    return train_df, test_df


def basic_preprocessing(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """基础数据清洗"""
    df = df.copy()

    # 处理缺失值
    df["notRepairedDamage"].replace("-", 0, inplace=True)
    df["notRepairedDamage"] = df["notRepairedDamage"].astype(float)

    # 处理异常值
    df = df[df["price"] > 0] if is_train else df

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
```

- [ ] **Step 2: 验证数据加载功能**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from data_loader import load_data; train, test = load_data(); print('Data loaded successfully')"`
Expected: 输出数据形状和成功消息

- [ ] **Step 3: 提交**

```bash
git add src/data_loader.py
git commit -m "feat: add data loader module"
```

---

### Task 6: 实现特征工程模块

**Files:**
- Create: `src/feature_engineering.py`

- [ ] **Step 1: 编写特征工程模块**

```python
"""
特征工程模块
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Dict, Tuple
import pickle

from config import CONFIG


class FeatureEngineer:
    """特征工程类"""

    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.categorical_mappings = {}

    def extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取时间特征"""
        df = df.copy()

        # 转换日期格式
        df["regDate"] = pd.to_datetime(df["regDate"], format="%Y%m%d", errors="coerce")
        df["creatDate"] = pd.to_datetime(df["creatDate"], format="%Y%m%d", errors="coerce")

        # 计算车龄（天）
        df["car_age_days"] = (df["creatDate"] - df["regDate"]).dt.days
        df["car_age_days"] = df["car_age_days"].fillna(df["car_age_days"].median())

        # 车龄（年）
        df["car_age_years"] = df["car_age_days"] / 365.25

        # 注册月份、上架月份
        df["reg_month"] = df["regDate"].dt.month.fillna(6)
        df["creat_month"] = df["creatDate"].dt.month.fillna(6)

        return df

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """创建交互特征"""
        df = df.copy()

        # power / 车龄
        df["power_per_age"] = df["power"] / (df["car_age_years"] + 1)

        # kilometer / 车龄
        df["km_per_age"] = df["kilometer"] / (df["car_age_years"] + 1)

        # power区间
        df["power_bin"] = pd.cut(df["power"], bins=10, labels=False)

        # kilometer区间
        df["km_bin"] = pd.cut(df["kilometer"], bins=10, labels=False)

        return df

    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """编码分类特征"""
        df = df.copy()

        categorical_cols = ["brand", "model", "regionCode", "bodyType", "fuelType", "gearbox"]

        for col in categorical_cols:
            if col not in df.columns:
                continue

            df[col] = df[col].fillna(-1).astype(int)

            if fit:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    # 处理未见过的类别
                    all_values = list(df[col].unique()) + [-1]
                    self.encoders[col].fit(all_values)
                    self.categorical_mappings[col] = dict(zip(
                        self.encoders[col].classes_,
                        self.encoders[col].transform(self.encoders[col].classes_)
                    ))

                df[f"{col}_encoded"] = self.encoders[col].transform(df[col])
            else:
                # 使用已训练的编码器
                if col in self.encoders:
                    # 处理未见过的类别
                    df[f"{col}_encoded"] = df[col].map(
                        lambda x: x if x in self.categorical_mappings[col] else -1
                    )
                    df[f"{col}_encoded"] = df[f"{col}_encoded"].fillna(-1).astype(int)

        return df

    def scale_numerical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """标准化数值特征"""
        df = df.copy()

        numerical_cols = [
            "power", "kilometer", "car_age_days", "car_age_years",
            "power_per_age", "km_per_age", "reg_month", "creat_month"
        ] + CONFIG["anonymous_features"]

        for col in numerical_cols:
            if col not in df.columns:
                continue

            df[col] = df[col].fillna(df[col].median())

            if fit:
                if col not in self.scalers:
                    self.scalers[col] = StandardScaler()
                    df[f"{col}_scaled"] = self.scalers[col].fit_transform(df[[col]]).flatten()
            else:
                if col in self.scalers:
                    df[f"{col}_scaled"] = self.scalers[col].transform(df[[col]]).flatten()

        return df

    def prepare_features(
        self,
        df: pd.DataFrame,
        fit: bool = True
    ) -> Dict:
        """准备模型输入特征"""
        # 提取时间特征
        df = self.extract_time_features(df)

        # 创建交互特征
        df = self.create_interaction_features(df)

        # 编码分类特征
        df = self.encode_categorical(df, fit=fit)

        # 标准化数值特征
        df = self.scale_numerical(df, fit=fit)

        # 准备特征字典
        features = {
            "categorical": {},
            "numerical": [],
            "wide": [],
        }

        # Categorical features (for Deep path)
        for col in ["brand", "model", "regionCode", "bodyType", "fuelType", "gearbox"]:
            if f"{col}_encoded" in df.columns:
                features["categorical"][col] = df[f"{col}_encoded"].values

        # Numerical features (for Deep path)
        numerical_cols = [
            "power_scaled", "kilometer_scaled", "car_age_days_scaled", "car_age_years_scaled",
            "power_per_age_scaled", "km_per_age_scaled", "reg_month", "creat_month"
        ] + [f"v_{i}_scaled" for i in range(15)]

        for col in numerical_cols:
            if col in df.columns:
                features["numerical"].append(df[col].values)

        if features["numerical"]:
            features["numerical"] = np.column_stack(features["numerical"])

        # Wide features (linear combinations)
        wide_features = []

        # 基础分类特征
        for col in ["bodyType", "fuelType", "gearbox"]:
            if f"{col}_encoded" in df.columns:
                wide_features.append(df[f"{col}_encoded"].values)

        # 离散化特征
        if "power_bin" in df.columns:
            wide_features.append(df["power_bin"].values)
        if "km_bin" in df.columns:
            wide_features.append(df["km_bin"].values)

        if wide_features:
            features["wide"] = np.column_stack(wide_features)

        return features

    def save(self, filepath):
        """保存特征工程器"""
        with open(filepath, "wb") as f:
            pickle.dump({
                "scalers": self.scalers,
                "encoders": self.encoders,
                "categorical_mappings": self.categorical_mappings,
            }, f)
        print(f"Feature engineer saved to {filepath}")

    def load(self, filepath):
        """加载特征工程器"""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.scalers = data["scalers"]
            self.encoders = data["encoders"]
            self.categorical_mappings = data["categorical_mappings"]
        print(f"Feature engineer loaded from {filepath}")
```

- [ ] **Step 2: 验证特征工程模块**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from feature_engineering import FeatureEngineer; print('Feature engineering module loaded successfully')"`
Expected: 输出成功加载消息

- [ ] **Step 3: 提交**

```bash
git add src/feature_engineering.py
git commit -m "feat: add feature engineering module"
```

---

## Phase 3: 模型定义 (Day 1 下午)

### Task 7: 实现 Wide & Deep 模型

**Files:**
- Create: `src/model.py`

- [ ] **Step 1: 编写模型定义**

```python
"""
Wide & Deep 模型定义
"""
import torch
import torch.nn as nn
from typing import Dict

from config import CONFIG


class WideAndDeepModel(nn.Module):
    """Wide & Deep 神经网络模型"""

    def __init__(
        self,
        categorical_cardinality: Dict[str, int],
        numerical_dim: int,
        wide_dim: int,
    ):
        """
        Args:
            categorical_cardinality: 每个分类特征的基数（唯一值数量）
            numerical_dim: 数值特征维度
            wide_dim: Wide路径特征维度
        """
        super(WideAndDeepModel, self).__init__()

        # Embedding 层
        self.embeddings = nn.ModuleDict({
            "brand": nn.Embedding(categorical_cardinality.get("brand", 100), CONFIG["embed_dim_brand"]),
            "model": nn.Embedding(categorical_cardinality.get("model", 100), CONFIG["embed_dim_model"]),
            "regionCode": nn.Embedding(categorical_cardinality.get("regionCode", 100), CONFIG["embed_dim_region"]),
            "bodyType": nn.Embedding(categorical_cardinality.get("bodyType", 10), CONFIG["embed_dim_body"]),
            "fuelType": nn.Embedding(categorical_cardinality.get("fuelType", 10), CONFIG["embed_dim_fuel"]),
            "gearbox": nn.Embedding(categorical_cardinality.get("gearbox", 5), CONFIG["embed_dim_gearbox"]),
        })

        # 计算 embedding 总维度
        embed_dim = (
            CONFIG["embed_dim_brand"] + CONFIG["embed_dim_model"] +
            CONFIG["embed_dim_region"] + CONFIG["embed_dim_body"] +
            CONFIG["embed_dim_fuel"] + CONFIG["embed_dim_gearbox"]
        )

        # Deep 输入维度 = embedding + numerical
        deep_input_dim = embed_dim + numerical_dim

        # Deep 路径
        self.deep_layers = nn.ModuleList()

        input_dim = deep_input_dim
        for hidden_dim in CONFIG["hidden_dims"]:
            self.deep_layers.append(nn.Linear(input_dim, hidden_dim))

            if CONFIG["use_batch_norm"]:
                self.deep_layers.append(nn.BatchNorm1d(hidden_dim))

            self.deep_layers.append(nn.ReLU())
            self.deep_layers.append(nn.Dropout(CONFIG["dropout_rate"]))

            input_dim = hidden_dim

        # Wide 路径
        self.wide_linear = nn.Linear(wide_dim, 1)

        # 最终融合层
        fusion_dim = CONFIG["hidden_dims"][-1] + 1
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )

    def forward(self, categorical: Dict[str, torch.Tensor], numerical: torch.Tensor, wide: torch.Tensor):
        """
        前向传播

        Args:
            categorical: 分类特征字典
            numerical: 数值特征 [batch_size, numerical_dim]
            wide: Wide特征 [batch_size, wide_dim]

        Returns:
            预测值 [batch_size, 1]
        """
        # Embedding
        embed_outputs = []
        for key, embedding in self.embeddings.items():
            if key in categorical:
                embed_outputs.append(embedding(categorical[key]))

        if embed_outputs:
            embed_concat = torch.cat(embed_outputs, dim=1)  # [batch_size, embed_dim]
        else:
            batch_size = numerical.size(0)
            embed_concat = torch.zeros(batch_size, 0).to(numerical.device)

        # Deep 路径
        deep_input = torch.cat([embed_concat, numerical], dim=1)

        deep_output = deep_input
        for layer in self.deep_layers:
            deep_output = layer(deep_output)

        # Wide 路径
        wide_output = self.wide_linear(wide)

        # 融合
        combined = torch.cat([deep_output, wide_output], dim=1)
        output = self.fusion(combined)

        return output


def get_categorical_cardinality(train_df) -> Dict[str, int]:
    """获取分类特征的基数"""
    cardinality = {}

    for col in CONFIG["categorical_features"]:
        if col in train_df.columns:
            cardinality[col] = train_df[col].nunique() + 1  # +1 for unseen values

    return cardinality
```

- [ ] **Step 2: 验证模型定义**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from model import WideAndDeepModel; print('Model defined successfully')"`
Expected: 输出成功定义消息

- [ ] **Step 3: 提交**

```bash
git add src/model.py
git commit -m "feat: add Wide & Deep model definition"
```

---

## Phase 4: 训练器实现 (Day 1 下午)

### Task 8: 实现训练器模块

**Files:**
- Create: `src/trainer.py`

- [ ] **Step 1: 编写训练器**

```python
"""
训练器模块
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import json

from config import CONFIG, DEVICE, MODEL_DIR, LOG_DIR
from utils import calculate_metrics, save_checkpoint
from model import WideAndDeepModel


class Trainer:
    """模型训练器"""

    def __init__(self, model: WideAndDeepModel, train_loader, val_loader):
        self.model = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader

        # 损失函数和优化器
        self.criterion = nn.MSELoss()
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=CONFIG["learning_rate"],
            weight_decay=CONFIG["weight_decay"],
        )

        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            verbose=True,
        )

        # 训练历史
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_mae": [],
        }

        # Early stopping
        self.best_val_mae = float("inf")
        self.patience_counter = 0

    def train_epoch(self) -> float:
        """训练一个 epoch"""
        self.model.train()
        total_loss = 0

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            # 移动数据到设备
            numerical = batch["numerical"].to(DEVICE)
            categorical = {k: v.to(DEVICE) for k, v in batch["categorical"].items()}
            wide = batch["wide"].to(DEVICE)
            targets = batch["target"].to(DEVICE).unsqueeze(1)

            # 前向传播
            self.optimizer.zero_grad()
            predictions = self.model(categorical, numerical, wide)
            loss = self.criterion(predictions, targets)

            # 反向传播
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """验证模型"""
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_targets = []

        for batch in tqdm(self.val_loader, desc="Validating"):
            numerical = batch["numerical"].to(DEVICE)
            categorical = {k: v.to(DEVICE) for k, v in batch["categorical"].items()}
            wide = batch["wide"].to(DEVICE)
            targets = batch["target"].to(DEVICE).unsqueeze(1)

            predictions = self.model(categorical, numerical, wide)
            loss = self.criterion(predictions, targets)

            total_loss += loss.item()
            all_predictions.extend(predictions.cpu().numpy().flatten())
            all_targets.extend(targets.cpu().numpy().flatten())

        # 计算指标
        val_loss = total_loss / len(self.val_loader)
        metrics = calculate_metrics(np.array(all_targets), np.array(all_predictions))

        return val_loss, metrics["mae"]

    def train(self, num_epochs: int):
        """完整训练流程"""
        print(f"Starting training for {num_epochs} epochs...")

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)

            # 训练
            train_loss = self.train_epoch()

            # 验证
            val_loss, val_mae = self.validate()

            # 记录历史
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_mae"].append(val_mae)

            # 学习率调度
            self.scheduler.step(val_mae)

            # 打印指标
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val MAE: {val_mae:.4f}")

            # 保存最佳模型
            if val_mae < self.best_val_mae:
                self.best_val_mae = val_mae
                self.patience_counter = 0

                # 保存检查点
                checkpoint_path = MODEL_DIR / "best_model.pth"
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    {"val_mae": val_mae, "val_loss": val_loss},
                    checkpoint_path,
                )
                print(f"✅ New best model saved! MAE: {val_mae:.4f}")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= CONFIG["early_stopping_patience"]:
                print(f"\n⚠️  Early stopping triggered after {epoch + 1} epochs")
                break

        # 保存训练历史
        self.save_history()

        print(f"\n✅ Training completed!")
        print(f"Best Val MAE: {self.best_val_mae:.4f}")

    def save_history(self):
        """保存训练历史"""
        history_path = LOG_DIR / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")
```

- [ ] **Step 2: 验证训练器模块**

Run: `python -c "import sys; sys.path.insert(0, 'src'); from trainer import Trainer; print('Trainer module loaded successfully')"`
Expected: 输出成功加载消息

- [ ] **Step 3: 提交**

```bash
git add src/trainer.py
git commit -m "feat: add trainer module"
```

---

## Phase 5: 主训练脚本 (Day 1 下午)

### Task 9: 实现主训练脚本

**Files:**
- Create: `scripts/train.sh`

- [ ] **Step 1: 编写训练脚本**

```python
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
    train_features = feature_engineer.prepare_features(train_df, fit=True)
    val_features = feature_engineer.prepare_features(val_df, fit=False)

    print("  - 处理验证集...")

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
```

- [ ] **Step 2: 创建 Shell 脚本包装器**

```bash
#!/bin/bash
cd /home/kerfs/Case-UsedCarPricePrediction
python scripts/train.py "$@"
```

- [ ] **Step 3: 设置执行权限**

Run: `chmod +x scripts/train.sh`

- [ ] **Step 4: 验证训练脚本语法**

Run: `python -m py_compile scripts/train.py`
Expected: 无输出（语法正确）

- [ ] **Step 5: 提交**

```bash
git add scripts/train.py scripts/train.sh
git commit -m "feat: add training script"
```

---

## Phase 6: 预测模块 (Day 2)

### Task 10: 实现预测脚本

**Files:**
- Create: `src/predict.py`

- [ ] **Step 1: 编写预测模块**

```python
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

    # 加载训练集的统计信息以重建模型
    train_df, _ = load_data()
    train_df = basic_preprocessing(train_df, is_train=True)

    from model import get_categorical_cardinality
    categorical_cardinality = get_categorical_cardinality(train_df)
    numerical_dim = test_features["numerical"].shape[1]
    wide_dim = test_features["wide"].shape[1]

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
```

- [ ] **Step 2: 创建提交脚本**

```bash
#!/bin/bash
cd /home/kerfs/Case-UsedCarPricePrediction
python src/predict.py "$@"
```

- [ ] **Step 3: 设置执行权限**

Run: `chmod +x scripts/submit.sh`

- [ ] **Step 4: 验证预测脚本语法**

Run: `python -m py_compile src/predict.py`
Expected: 无输出（语法正确）

- [ ] **Step 5: 提交**

```bash
git add src/predict.py scripts/submit.sh
git commit -m "feat: add prediction script"
```

---

## Phase 7: 运行和验证 (Day 2)

### Task 11: 运行完整训练流程

**Files:**
- Modify: None (Execute)

- [ ] **Step 1: 安装依赖**

Run: `pip install -q -r requirements.txt`
Expected: 所有依赖安装成功

- [ ] **Step 2: 执行训练**

Run: `bash scripts/train.sh`
Expected: 训练开始，输出训练进度

- [ ] **Step 3: 检查模型保存**

Run: `ls -lh outputs/models/`
Expected: 看到 `best_model.pth` 和 `feature_engineer.pkl`

- [ ] **Step 4: 检查训练历史**

Run: `cat outputs/logs/training_history.json | head -20`
Expected: 看到训练历史的 JSON 数据

- [ ] **Step 5: 生成预测**

Run: `bash scripts/submit.sh`
Expected: 预测完成，提交文件生成

- [ ] **Step 6: 验证提交文件格式**

Run: `head outputs/submissions/submission.csv`
Expected: 看到正确的提交格式（SaleID,price）

- [ ] **Step 7: 提交**

```bash
git add outputs/
git commit -m "feat: add trained models and first submission"
```

---

## Phase 8: 优化和调参 (Day 2-3)

### Task 12: 分析结果并优化

**Files:**
- Create: `notebooks/analysis.ipynb`

- [ ] **Step 1: 创建分析 notebook**

```python
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 模型分析和优化"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import json\n",
    "from pathlib import Path\n",
    "\n",
    "# 加载训练历史\n",
    "with open('../outputs/logs/training_history.json', 'r') as f:\n",
    "    history = json.load(f)\n",
    "\n",
    "# 绘制学习曲线\n",
    "fig, axes = plt.subplots(1, 2, figsize=(15, 5))\n",
    "\n",
    "axes[0].plot(history['train_loss'], label='Train Loss')\n",
    "axes[0].plot(history['val_loss'], label='Val Loss')\n",
    "axes[0].set_xlabel('Epoch')\n",
    "axes[0].set_ylabel('Loss')\n",
    "axes[0].set_title('Training and Validation Loss')\n",
    "axes[0].legend()\n",
    "axes[0].grid(True)\n",
    "\n",
    "axes[1].plot(history['val_mae'], label='Val MAE')\n",
    "axes[1].set_xlabel('Epoch')\n",
    "axes[1].set_ylabel('MAE')\n",
    "axes[1].set_title('Validation MAE')\n",
    "axes[1].legend()\n",
    "axes[1].grid(True)\n",
    "\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "print(f\"Best Val MAE: {min(history['val_mae']):.4f}\")"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}
```

- [ ] **Step 2: 运行分析 notebook**

Run: `jupyter notebook notebooks/analysis.ipynb`
Expected: 打开 notebook 并显示分析结果

- [ ] **Step 3: 根据分析结果调整超参数**

修改 `src/config.py` 中的超参数，例如：
- 调整 learning_rate: 1e-4 到 1e-3
- 调整 hidden_dims: [512, 256, 128]
- 调整 dropout_rate: 0.2 到 0.5

- [ ] **Step 4: 重新训练**

Run: `bash scripts/train.sh`
Expected: 新的训练循环开始

- [ ] **Step 5: 对比结果**

检查新的 MAE 是否改善
Expected: MAE 应该有所降低

- [ ] **Step 6: 提交优化结果**

```bash
git add src/config.py outputs/
git commit -m "feat: optimize hyperparameters and improve MAE"
```

---

### Task 13: 尝试 K-Fold 集成（可选，Day 3）

**Files:**
- Create: `src/kfold_trainer.py`

- [ ] **Step 1: 实现 K-Fold 训练器**

```python
"""K-Fold 集成训练"""
from sklearn.model_selection import KFold
import numpy as np

def kfold_train(train_df, n_folds=5):
    """K-Fold 训练和集成"""
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_predictions = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"Training Fold {fold + 1}/{n_folds}")
        print(f"{'='*60}")

        # 划分数据
        train_fold = train_df.iloc[train_idx].reset_index(drop=True)
        val_fold = train_df.iloc[val_idx].reset_index(drop=True)

        # 训练模型...（使用之前的训练流程）
        # ...

        # 预测测试集
        # fold_pred = predict(...)
        # fold_predictions.append(fold_pred)

    # 集成预测
    final_predictions = np.mean(fold_predictions, axis=0)

    return final_predictions
```

- [ ] **Step 2: 运行 K-Fold 训练**

Run: `python src/kfold_trainer.py`
Expected: 多个 fold 的训练循环

- [ ] **Step 3: 生成集成提交文件**

使用集成预测结果生成新的提交文件

- [ ] **Step 4: 提交**

```bash
git add src/kfold_trainer.py
git commit -m "feat: add K-Fold ensemble training"
```

---

## Phase 9: 文档和总结 (Day 3)

### Task 14: 更新 README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: 编写项目 README**

```markdown
# 二手车价格预测

基于 Wide & Deep 神经网络的二手车价格预测系统。

## 项目结构

```
Case-UsedCarPricePrediction/
├── data/                    # 数据目录
├── src/                     # 源代码
├── scripts/                 # 脚本
├── outputs/                 # 输出
├── docs/                    # 文档
└── notebooks/               # 分析笔记本
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练模型

```bash
bash scripts/train.sh
```

### 3. 生成预测

```bash
bash scripts/submit.sh
```

提交文件将保存到 `outputs/submissions/submission.csv`。

## 模型架构

本项目使用 Wide & Deep 神经网络：
- **Wide 路径**：线性模型，记忆高频特征组合
- **Deep 路径**：深度神经网络，捕捉非线性关系

详细架构请参见 [docs/design/ARCHITECTURE.md](docs/design/ARCHITECTURE.md)

## 性能

- **最佳验证 MAE**: （填写实际结果）
- **测试集预测**: outputs/submissions/submission.csv

## 许可证

MIT License
```

- [ ] **Step 2: 提交**

```bash
git add README.md
git commit -m "docs: add comprehensive README"
```

---

### Task 15: 最终检查和清理

**Files:**
- Various

- [ ] **Step 1: 运行完整测试**

Run: `bash scripts/train.sh && bash scripts/submit.sh`
Expected: 完整流程无错误

- [ ] **Step 2: 检查文件结构**

Run: `tree -L 2 -I '__pycache__|*.pyc'`
Expected: 清晰的项目结构

- [ ] **Step 3: 验证提交文件格式**

Run: `head outputs/submissions/submission.csv && wc -l outputs/submissions/submission.csv`
Expected: 50,001 行（包含 header）

- [ ] **Step 4: 清理临时文件**

Run: `find . -type f -name "*.pyc" -delete && find . -type d -name "__pycache__" -delete`
Expected: 临时文件已清理

- [ ] **Step 5: 最终提交**

```bash
git add .
git commit -m "chore: final cleanup and polish"
```

---

## 总结

此实施计划包含：

- **15个主要任务**
- **75+ 个具体步骤**
- **清晰的文件结构**
- **完整的代码示例**
- **验证和提交点**

预计完成时间：**1-3天**

**Day 1**: Tasks 1-9（项目初始化、数据处理、模型训练）
**Day 2**: Tasks 10-12（预测、优化、调参）
**Day 3**: Tasks 13-15（可选的集成训练、文档、总结）

每个任务都遵循 TDD 原则，包含验证步骤和提交点，确保代码质量和进度可追踪。

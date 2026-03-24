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
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"
print(f"Using device: {DEVICE}")

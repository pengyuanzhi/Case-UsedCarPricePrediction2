#!/usr/bin/env python3
"""
V2 训练脚本 - 使用隔离的保存路径
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from src.trainer import Trainer
from src.config import CONFIG, DEVICE, MODEL_DIR
from src.utils import set_seed
from src.data_module import create_data_loaders
from src.model import WideAndDeepModel
import torch.nn as nn

# 导入原有的 Trainer 类并修改
class V2Trainer(Trainer):
    """V2 训练器 - 使用隔离的保存路径"""

    def __init__(self, model, train_loader, val_loader, checkpoint_path):
        super().__init__(model, train_loader, val_loader)
        self.checkpoint_path = checkpoint_path

    def train(self, num_epochs: int):
        """完整训练流程 - 覆盖保存路径"""
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        from tqdm import tqdm
        import numpy as np
        from src.utils import calculate_metrics, save_checkpoint
        import json

        print(f"Starting V2 training for {num_epochs} epochs...")
        print(f"Checkpoint will be saved to: {self.checkpoint_path}")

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

            # 保存最佳模型 - 使用自定义路径
            if val_mae < self.best_val_mae:
                self.best_val_mae = val_mae
                self.patience_counter = 0

                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    {"val_mae": val_mae, "val_loss": val_loss},
                    self.checkpoint_path,
                )
                print(f"✅ New best V2 model saved! MAE: {val_mae:.4f}")
            else:
                self.patience_counter += 1

            # Early stopping
            if self.patience_counter >= CONFIG["early_stopping_patience"]:
                print(f"\n⚠️  Early stopping triggered after {epoch + 1} epochs")
                break

        # 保存训练历史
        history_path = MODEL_DIR.parent / "logs" / "training_v2_history.json"
        with open(history_path, "w") as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")

        print(f"\n✅ V2 Training completed!")
        print(f"Best Val MAE: {self.best_val_mae:.4f}")


def train_v2():
    """V2 训练流程"""
    print("=" * 60)
    print("V2 模型训练 - 统计特征 + 大模型")
    print("=" * 60)

    set_seed(CONFIG["random_state"])

    # 1. 准备数据
    print("\n[1/4] 准备数据...")
    train_loader, val_loader, feature_engineer = create_data_loaders(
        target_col="price",  # 启用统计特征
    )

    # 2. 创建模型 (V2 大模型配置)
    print("\n[2/4] 创建 V2 模型...")

    # 获取类别特征基数
    categorical_cardinality = {}
    for col, encoder in feature_engineer.encoders.items():
        categorical_cardinality[col] = len(encoder.classes_)

    numerical_dim = train_loader.dataset[0]["numerical"].shape[0]
    wide_dim = train_loader.dataset[0]["wide"].shape[0]

    print(f"  - Categorical cardinality: {categorical_cardinality}")
    print(f"  - Numerical dim: {numerical_dim}")
    print(f"  - Wide dim: {wide_dim}")

    model = WideAndDeepModel(
        categorical_cardinality=categorical_cardinality,
        numerical_dim=numerical_dim,
        wide_dim=wide_dim,
        embed_dim_brand=CONFIG["embed_dim_brand"],
        embed_dim_model=CONFIG["embed_dim_model"],
        embed_dim_region=CONFIG["embed_dim_region"],
        embed_dim_body=CONFIG["embed_dim_body"],
        embed_dim_fuel=CONFIG["embed_dim_fuel"],
        embed_dim_gearbox=CONFIG["embed_dim_gearbox"],
        hidden_dims=CONFIG["hidden_dims"],
        dropout_rate=CONFIG["dropout_rate"],
        use_batch_norm=CONFIG["use_batch_norm"],
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  - Total parameters: {total_params:,}")

    # 3. 创建训练器 (使用隔离路径)
    print("\n[3/4] 创建训练器...")
    v2_checkpoint_path = MODEL_DIR / "best_model_v2.pth"
    trainer = V2Trainer(model, train_loader, val_loader, v2_checkpoint_path)

    # 4. 训练
    print("\n[4/4] 开始训练...")
    trainer.train(CONFIG["epochs"])

    print(f"\n{'='*60}")
    print(f"V2 模型训练完成!")
    print(f"Best Val MAE: {trainer.best_val_mae:.4f}")
    print(f"Model saved to: {v2_checkpoint_path}")
    print(f"{'='*60}")

    return trainer, feature_engineer


if __name__ == '__main__':
    trainer, feature_engineer = train_v2()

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

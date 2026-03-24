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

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
        self.statistics = {}  # 存储统计特征（品牌/车型/地区价格统计）

    def extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取时间特征

        Args:
            df: 输入数据框，必须包含 regDate 和 creatDate 列

        Returns:
            包含时间特征的数据框，包括：
            - car_age_days: 车龄（天数）
            - car_age_years: 车龄（年数）
            - reg_month: 注册月份（1-12）
            - creat_month: 上架月份（1-12）
        """
        df = df.copy()

        # 转换日期格式
        df["regDate"] = pd.to_datetime(df["regDate"], format="%Y%m%d", errors="coerce")
        df["creatDate"] = pd.to_datetime(df["creatDate"], format="%Y%m%d", errors="coerce")

        # 计算车龄（天）
        df["car_age_days"] = (df["creatDate"] - df["regDate"]).dt.days
        # Handle negative ages (future regDate)
        df.loc[df["car_age_days"] < 0, "car_age_days"] = 0
        df["car_age_days"] = df["car_age_days"].fillna(df["car_age_days"].median())

        # 车龄（年）
        df["car_age_years"] = df["car_age_days"] / 365.25

        # 注册月份、上架月份（保持0-12范围）
        df["reg_month"] = df["regDate"].dt.month.fillna(6)
        df["creat_month"] = df["creatDate"].dt.month.fillna(6)
        # Clip to valid range
        df["reg_month"] = df["reg_month"].clip(1, 12)
        df["creat_month"] = df["creat_month"].clip(1, 12)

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

    def add_statistical_features(self, df: pd.DataFrame, fit: bool = True, target_col: str = None) -> pd.DataFrame:
        """添加统计特征（品牌/车型/地区价格统计）

        Args:
            df: 输入数据框
            fit: 是否拟合统计特征（训练时为True，预测时为False）
            target_col: 目标列名称（训练时需要）

        Returns:
            添加了统计特征的数据框
        """
        df = df.copy()

        if fit and target_col is not None and target_col in df.columns:
            # 计算品牌统计特征
            brand_stats = df.groupby('brand')[target_col].agg(['mean', 'count', 'std'])
            brand_stats.columns = ['brand_price_mean', 'brand_count', 'brand_price_std']
            brand_stats['brand_price_std'] = brand_stats['brand_price_std'].fillna(0)
            self.statistics['brand'] = brand_stats

            # 计算车型统计特征
            model_stats = df.groupby('model')[target_col].agg(['mean', 'count', 'std'])
            model_stats.columns = ['model_price_mean', 'model_count', 'model_price_std']
            model_stats['model_price_std'] = model_stats['model_price_std'].fillna(0)
            self.statistics['model'] = model_stats

            # 计算地区统计特征
            region_stats = df.groupby('regionCode')[target_col].agg(['mean', 'count', 'std'])
            region_stats.columns = ['region_price_mean', 'region_count', 'region_price_std']
            region_stats['region_price_std'] = region_stats['region_price_std'].fillna(0)
            self.statistics['regionCode'] = region_stats

        # 使用统计特征
        if 'brand' in self.statistics:
            df = df.merge(self.statistics['brand'], left_on='brand', right_index=True, how='left')
            df['brand_price_mean'] = df['brand_price_mean'].fillna(df['brand_price_mean'].median())
            df['brand_count'] = df['brand_count'].fillna(0)
            df['brand_price_std'] = df['brand_price_std'].fillna(0)

        if 'model' in self.statistics:
            df = df.merge(self.statistics['model'], left_on='model', right_index=True, how='left')
            df['model_price_mean'] = df['model_price_mean'].fillna(df['model_price_mean'].median())
            df['model_count'] = df['model_count'].fillna(0)
            df['model_price_std'] = df['model_price_std'].fillna(0)

        if 'regionCode' in self.statistics:
            df = df.merge(self.statistics['regionCode'], left_on='regionCode', right_index=True, how='left')
            df['region_price_mean'] = df['region_price_mean'].fillna(df['region_price_mean'].median())
            df['region_count'] = df['region_count'].fillna(0)
            df['region_price_std'] = df['region_price_std'].fillna(0)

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
                    # 处理未见过的类别 - map to -1, then transform
                    # Get the encoded value for the -1 category (which represents unknown)
                    unknown_encoded = self.categorical_mappings[col].get(-1, 0)

                    # Map original values to encoded values, use unknown_encoded for unseen
                    df[f"{col}_encoded"] = df[col].map(
                        lambda x: self.categorical_mappings[col].get(x, unknown_encoded)
                    )
                    df[f"{col}_encoded"] = df[f"{col}_encoded"].astype(int)

        return df

    def scale_numerical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """标准化数值特征"""
        df = df.copy()

        numerical_cols = [
            "power", "kilometer", "car_age_days", "car_age_years",
            "power_per_age", "km_per_age", "reg_month", "creat_month"
        ] + CONFIG["anonymous_features"]

        # 添加统计特征
        statistical_cols = [
            "brand_price_mean", "brand_count", "brand_price_std",
            "model_price_mean", "model_count", "model_price_std",
            "region_price_mean", "region_count", "region_price_std"
        ]

        for col in numerical_cols + statistical_cols:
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
        fit: bool = True,
        target_col: str = None
    ) -> Dict:
        """准备模型输入特征

        Args:
            df: 输入数据框
            fit: 是否拟合编码器和标准化器（训练时为True，预测时为False）
            target_col: 目标列名称（可选，用于统计特征）

        Returns:
            包含以下键的特征字典：
            - categorical: 分类特征字典（用于Deep路径）
            - numerical: 数值特征数组（用于Deep路径）
            - wide: 宽特征数组（用于Wide路径）

        Raises:
            ValueError: 当输入数据框为空时
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")

        # 提取时间特征
        df = self.extract_time_features(df)

        # 创建交互特征
        df = self.create_interaction_features(df)

        # 添加统计特征（如果有目标列）
        if target_col and target_col in df.columns:
            df = self.add_statistical_features(df, fit=fit, target_col=target_col)
        elif self.statistics:  # 使用已保存的统计特征
            df = self.add_statistical_features(df, fit=False, target_col=None)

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
        # Note: reg_month and creat_month excluded (already in 1-12 range, not scaled)
        numerical_cols = [
            "power_scaled", "kilometer_scaled", "car_age_days_scaled", "car_age_years_scaled",
            "power_per_age_scaled", "km_per_age_scaled"
        ] + [f"v_{i}_scaled" for i in range(15)]

        # 添加统计特征
        statistical_cols = [
            "brand_price_mean_scaled", "brand_count_scaled", "brand_price_std_scaled",
            "model_price_mean_scaled", "model_count_scaled", "model_price_std_scaled",
            "region_price_mean_scaled", "region_count_scaled", "region_price_std_scaled"
        ]

        numerical_cols = numerical_cols + statistical_cols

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
                "statistics": self.statistics,
            }, f)
        print(f"Feature engineer saved to {filepath}")

    def load(self, filepath):
        """加载特征工程器"""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.scalers = data["scalers"]
            self.encoders = data["encoders"]
            self.categorical_mappings = data["categorical_mappings"]
            # 加载统计特征（如果有）
            if "statistics" in data:
                self.statistics = data["statistics"]
        print(f"Feature engineer loaded from {filepath}")

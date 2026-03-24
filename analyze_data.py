import pandas as pd
import numpy as np

# 加载数据
train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')

print("=== 数据分析 ===")
print(f"\n数据形状: {train_df.shape}")
print(f"\n价格统计:")
print(train_df['price'].describe())

print(f"\n品牌分布 (top 10):")
print(train_df['brand'].value_counts().head(10))

print(f"\n车型分布 (top 10):")
print(train_df['model'].value_counts().head(10))

print(f"\n地区分布 (top 10):")
print(train_df['regionCode'].value_counts().head(10))

# 计算品牌统计特征
print(f"\n=== 品牌价格分析 ===")
brand_stats = train_df.groupby('brand')['price'].agg(['mean', 'count', 'std'])
brand_stats.columns = ['brand_price_mean', 'brand_count', 'brand_price_std']
print(brand_stats.head(10))

print(f"\n=== 车型价格分析 ===")
model_stats = train_df.groupby('model')['price'].agg(['mean', 'count', 'std'])
model_stats.columns = ['model_price_mean', 'model_count', 'model_price_std']
print(model_stats.head(10))

print(f"\n=== 相关性分析 ===")
# 计数值特征相关性
numerical_features = ['power', 'kilometer', 'regDate', 'creatDate', 'price']
corr = train_df[numerical_features].corr()
print(corr['price'].sort_values(ascending=False))

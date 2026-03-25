#!/usr/bin/env python3
"""
数据深度分析 - Sprint 1任务1.1
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def analyze_price_distribution():
    """分析价格分布"""
    print("=" * 60)
    print("价格分布分析")
    print("=" * 60)

    # 加载数据
    train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ')

    # 基础统计
    print("\n[1] 价格基础统计:")
    print(train_df['price'].describe())
    print(f"\n偏度 (Skewness): {train_df['price'].skew():.4f}")
    print(f"峰度 (Kurtosis): {train_df['price'].kurtosis():.4f}")

    # 检查log变换效果
    train_df['log_price'] = np.log1p(train_df['price'])
    print(f"\nLog价格偏度: {train_df['log_price'].skew():.4f}")
    print(f"Log价格峰度: {train_df['log_price'].kurtosis():.4f}")

    # 异常值检测 (IQR方法)
    print("\n[2] 异常值检测 (IQR方法):")
    Q1 = train_df['price'].quantile(0.25)
    Q3 = train_df['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = train_df[(train_df['price'] < lower_bound) | (train_df['price'] > upper_bound)]
    print(f"异常值数量: {len(outliers)} ({len(outliers)/len(train_df)*100:.2f}%)")
    print(f"下界: {lower_bound:.2f}")
    print(f"上界: {upper_bound:.2f}")

    # 价格区间分析
    print("\n[3] 价格区间分析:")
    bins = [0, 1000, 3000, 5000, 8000, 12000, 20000, 50000, float('inf')]
    labels = ['<1K', '1-3K', '3-5K', '5-8K', '8-12K', '12-20K', '20-50K', '>50K']
    train_df['price_range'] = pd.cut(train_df['price'], bins=bins, labels=labels)
    print(train_df['price_range'].value_counts().sort_index())

    # 类别特征的价格分布
    print("\n[4] 类别特征价格分析:")
    categorical_cols = ['brand', 'bodyType', 'fuelType', 'gearbox']
    for col in categorical_cols:
        if col in train_df.columns:
            stats = train_df.groupby(col)['price'].agg(['mean', 'count', 'std'])
            stats = stats.sort_values('mean', ascending=False)
            print(f"\n{col} (Top 5 by mean price):")
            print(stats.head(5))

    # 时间趋势分析
    print("\n[5] 时间趋势分析:")
    train_df['regDate'] = pd.to_datetime(train_df['regDate'], format='%Y%m%d', errors='coerce')
    train_df['reg_year'] = train_df['regDate'].dt.year
    year_stats = train_df.groupby('reg_year')['price'].agg(['mean', 'count'])
    print(year_stats)

    # 保存处理建议
    print("\n[6] 数据处理建议:")
    recommendations = {
        'log_transform': train_df['price'].skew() > 1.5,
        'remove_outliers': len(outliers) > 0,
        'use_log_price': train_df['log_price'].skew() < train_df['price'].skew()
    }
    for key, value in recommendations.items():
        print(f"  {key}: {value}")

    return train_df, recommendations

if __name__ == '__main__':
    df, rec = analyze_price_distribution()
    print(f"\n分析完成!")
    print(f"建议: {'使用log变换' if rec['log_transform'] else '保持原价格'}")

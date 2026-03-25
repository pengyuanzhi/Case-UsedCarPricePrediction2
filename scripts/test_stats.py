#!/usr/bin/env python3
"""Test script to verify statistical features are created correctly"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np

# Load a small sample to test
print("Loading data...")
train_df = pd.read_csv('data/used_car_train_20200313.csv', sep=' ', nrows=1000)
test_df = pd.read_csv('data/used_car_testB_20200421.csv', sep=' ', nrows=100)

print(f"\nTrain shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Compute statistical features from training set
print("\nComputing statistical features...")
for col in ['brand', 'model', 'regionCode']:
    stats = train_df.groupby(col)['price'].agg(['mean', 'median', 'std', 'count'])
    stats.columns = [f'{col}_{s}' for s in stats.columns]
    print(f"  {col} stats: {list(stats.columns)}")

    # Merge to training set
    train_df = train_df.drop(columns=[f'{col}_{s}' for s in ['mean', 'median', 'std', 'count']], errors='ignore')
    train_df = train_df.merge(stats, left_on=col, right_index=True, how='left')

    # Merge to test set
    test_df = test_df.merge(stats, left_on=col, right_index=True, how='left')

    # Fill NaN in test set with training median
    for stat_col in stats.columns:
        test_df[stat_col] = test_df[stat_col].fillna(train_df[stat_col].median())

# Check results
stat_features = ['brand_mean', 'brand_median', 'brand_std', 'brand_count',
                 'model_mean', 'model_median', 'model_std', 'model_count',
                 'regionCode_mean', 'regionCode_median', 'regionCode_std', 'regionCode_count']

print(f"\nFinal check:")
print(f"  Train has all stat features: {all(col in train_df.columns for col in stat_features)}")
print(f"  Test has all stat features: {all(col in test_df.columns for col in stat_features)}")

# Test filtering features
feature_cols = stat_features + ['brand', 'model', 'power', 'price']
available_features = [col for col in feature_cols if col in train_df.columns and col in test_df.columns]
print(f"\n  Available features (both train and test): {len(available_features)}")
print(f"  Features: {available_features}")

# Test accessing
try:
    X = train_df[available_features]
    X_test = test_df[available_features]
    print(f"\n✅ SUCCESS: Can access features from both datasets")
    print(f"  X shape: {X.shape}")
    print(f"  X_test shape: {X_test.shape}")
except KeyError as e:
    print(f"\n❌ ERROR: {e}")

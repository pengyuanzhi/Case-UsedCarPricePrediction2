#!/usr/bin/env python3
"""
模型集成脚本 - 组合NN和LightGBM的预测
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pandas as pd
import numpy as np
from pathlib import Path


def ensemble_predictions(nn_pred_path: str, lgb_pred_path: str, weights: list = None):
    """
    集成NN和LightGBM的预测

    Args:
        nn_pred_path: NN预测文件路径
        lgb_pred_path: LightGBM预测文件路径
        weights: 权重 [nn_weight, lgb_weight]，默认为[0.5, 0.5]
    """
    print("=" * 60)
    print("模型集成预测")
    print("=" * 60)

    if weights is None:
        weights = [0.5, 0.5]

    # 读取预测
    print("\n[1/4] 读取预测文件...")
    nn_pred = pd.read_csv(nn_pred_path)
    lgb_pred = pd.read_csv(lgb_pred_path)

    print(f"NN预测: {nn_pred.shape}")
    print(f"LGB预测: {lgb_pred.shape}")

    # 验证SaleID一致
    assert (nn_pred['SaleID'].values == lgb_pred['SaleID'].values).all(), "SaleID不一致！"

    # 提取价格
    nn_price = nn_pred['price'].values
    lgb_price = lgb_pred['price'].values

    print(f"\nNN价格统计:")
    print(f"  范围: [{nn_price.min():.2f}, {nn_price.max():.2f}]")
    print(f"  均值: {nn_price.mean():.2f}")
    print(f"  标准差: {nn_price.std():.2f}")

    print(f"\nLGB价格统计:")
    print(f"  范围: [{lgb_price.min():.2f}, {lgb_price.max():.2f}]")
    print(f"  均值: {lgb_price.mean():.2f}")
    print(f"  标准差: {lgb_price.std():.2f}")

    # 集成预测
    print(f"\n[2/4] 集成预测 (权重: NN={weights[0]}, LGB={weights[1]})...")
    ensemble_price = weights[0] * nn_price + weights[1] * lgb_price

    # 确保非负
    ensemble_price = np.maximum(ensemble_price, 0)

    print(f"\n集成后价格统计:")
    print(f"  范围: [{ensemble_price.min():.2f}, {ensemble_price.max():.2f}]")
    print(f"  均值: {ensemble_price.mean():.2f}")
    print(f"  标准差: {ensemble_price.std():.2f}")

    # 尝试不同权重组合
    print("\n[3/4] 测试不同权重组合...")
    weight_combinations = [
        (1.0, 0.0),  # 纯NN
        (0.0, 1.0),  # 纯LGB
        (0.7, 0.3),  # NN为主
        (0.3, 0.7),  # LGB为主
        (0.5, 0.5),  # 平均
        (0.6, 0.4),  # NN偏重
        (0.4, 0.6),  # LGB偏重
    ]

    results = []
    for w_nn, w_lgb in weight_combinations:
        combined = w_nn * nn_price + w_lgb * lgb_price
        combined = np.maximum(combined, 0)
        results.append({
            'weight_nn': w_nn,
            'weight_lgb': w_lgb,
            'mean': combined.mean(),
            'std': combined.std(),
            'min': combined.min(),
            'max': combined.max(),
        })

    results_df = pd.DataFrame(results)
    print("\n权重组合比较:")
    print(results_df)

    # 保存所有权重组合的预测
    print("\n[4/4] 保存预测文件...")

    submission_dir = Path(__file__).parent.parent / "outputs" / "submissions"
    submission_dir.mkdir(parents=True, exist_ok=True)

    # 保存主预测
    submission = pd.DataFrame({
        'SaleID': nn_pred['SaleID'],
        'price': ensemble_price
    })
    submission_path = submission_dir / 'submission_ensemble.csv'
    submission.to_csv(submission_path, index=False)
    print(f"✅ 主预测已保存: {submission_path}")

    # 保存不同权重组合
    for _, row in results_df.iterrows():
        w_nn = row['weight_nn']
        w_lgb = row['weight_lgb']
        combined = w_nn * nn_price + w_lgb * lgb_price
        combined = np.maximum(combined, 0)

        submission = pd.DataFrame({
            'SaleID': nn_pred['SaleID'],
            'price': combined
        })
        filename = f'submission_ensemble_nn{w_nn}_lgb{w_lgb}.csv'
        submission_path = submission_dir / filename
        submission.to_csv(submission_path, index=False)

    print(f"✅ 所有权重组合已保存")

    # 分析最佳权重
    print("\n" + "="*60)
    print("建议:")
    print("- 如果NN验证MAE更低: 使用NN为主的权重 (如0.7, 0.3)")
    print("- 如果LGB验证MAE更低: 使用LGB为主的权重 (如0.3, 0.7)")
    print("- 如果两者接近: 使用平均权重 (0.5, 0.5)")
    print("="*60)

    return submission


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='集成NN和LightGBM预测')
    parser.add_argument('--nn', type=str,
                       default='outputs/submissions/submission.csv',
                       help='NN预测文件路径')
    parser.add_argument('--lgb', type=str,
                       default='outputs/submissions/submission_lightgbm.csv',
                       help='LightGBM预测文件路径')
    parser.add_argument('--weight_nn', type=float, default=0.5,
                       help='NN权重 (默认: 0.5)')
    parser.add_argument('--weight_lgb', type=float, default=0.5,
                       help='LightGBM权重 (默认: 0.5)')

    args = parser.parse_args()

    # 归一化权重
    total = args.weight_nn + args.weight_lgb
    weights = [args.weight_nn / total, args.weight_lgb / total]

    ensemble_predictions(args.nn, args.lgb, weights)

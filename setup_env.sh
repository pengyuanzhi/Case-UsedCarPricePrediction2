#!/bin/bash

echo "========================================="
echo "环境设置脚本 - 二手车价格预测项目"
echo "========================================="
echo ""

# 检查 Python 版本
echo "检查 Python 版本..."
python3 --version

# 尝试创建虚拟环境
echo ""
echo "尝试创建 Python 虚拟环境..."
if python3 -m venv venv 2>/dev/null; then
    echo "✅ 虚拟环境创建成功！"

    echo ""
    echo "激活虚拟环境..."
    source venv/bin/activate

    echo ""
    echo "升级 pip..."
    pip install --upgrade pip -q

    echo ""
    echo "安装项目依赖..."
    pip install -q torch pandas numpy scikit-learn matplotlib seaborn tqdm tensorboard

    echo ""
    echo "✅ 环境设置完成！"
    echo ""
    echo "使用方法："
    echo "  1. 激活虚拟环境: source venv/bin/activate"
    echo "  2. 运行训练: python scripts/train.py"
    echo "  3. 生成预测: python src/predict.py"
    echo "  4. 退出环境: deactivate"
else
    echo ""
    echo "❌ 无法创建虚拟环境"
    echo ""
    echo "请先安装 python3-venv:"
    echo "  sudo apt update"
    echo "  sudo apt install python3-venv python3-pip -y"
    echo ""
    echo "然后重新运行此脚本。"
fi

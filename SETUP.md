# 环境设置指南

## 问题
当前系统缺少 Python 虚拟环境和包管理工具（pip）。

## 解决方案

### 选项 1：安装系统依赖（推荐）

```bash
# 更新包列表
sudo apt update

# 安装 Python 虚拟环境和 pip
sudo apt install python3-venv python3-pip -y

# 运行设置脚本
./setup_env.sh

# 或手动创建环境
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 选项 2：使用系统级安装（不推荐但快速）

```bash
# 安装 pip（如果没有）
sudo apt install python3-pip -y

# 安装依赖到用户目录
pip3 install --user torch pandas numpy scikit-learn matplotlib seaborn tqdm tensorboard

# 运行训练
python3 scripts/train.py
```

### 选项 3：使用 Google Colab / Kaggle（推荐用于快速实验）

1. 上传项目到 Google Drive
2. 在 Colab 中打开
3. 安装依赖并运行

```python
# 在 Colab 中运行
!pip install torch pandas numpy scikit-learn matplotlib seaborn tqdm tensorboard

# 挂载 Drive
from google.colab import drive
drive.mount('/content/drive')

# 切换到项目目录
%cd /content/drive/MyDrive/Case-UsedCarPricePrediction

# 运行训练
!python scripts/train.py
```

## 快速开始（在正确设置后）

```bash
# 激活虚拟环境
source venv/bin/activate

# 运行训练
python scripts/train.py

# 生成预测
python src/predict.py

# 退出环境
deactivate
```

## 当前项目状态

✅ 所有代码已实现（10/15 任务）
- 完整的 Wide & Deep 模型
- 特征工程管道
- 训练和预测脚本

⏳ 待安装依赖并运行训练
⏳ 待生成提交文件

## 项目文件结构

```
Case-UsedCarPricePrediction/
├── src/
│   ├── config.py          # ✅ 配置
│   ├── utils.py           # ✅ 工具函数
│   ├── data_loader.py     # ✅ 数据加载
│   ├── feature_engineering.py  # ✅ 特征工程
│   ├── model.py           # ✅ Wide & Deep 模型
│   ├── trainer.py         # ✅ 训练器
│   └── predict.py         # ✅ 预测模块
├── scripts/
│   ├── train.py           # ✅ 训练脚本
│   └── submit.sh          # ✅ 提交脚本
├── data/
│   ├── used_car_train_20200313.csv
│   └── used_car_testB_20200421.csv
├── requirements.txt       # ✅ 依赖列表
└── setup_env.sh           # ✅ 环境设置脚本
```

## 注意事项

- 训练可能需要数小时（取决于硬件）
- GPU 可用会显著加速
- 建议在具有 GPU 的环境运行（Colab, Kaggle, 或本地 GPU）

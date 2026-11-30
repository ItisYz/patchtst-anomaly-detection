# PatchTST-AE 无监督时序异常检测系统

## 项目简介

本项目基于 PatchTST（Patch Time Series Transformer）自编码器实现无监督时序异常检测，针对云服务器 CPU 负载、工业传感器等时序数据，通过 Transformer 自注意力机制捕捉长距离时序依赖，依靠重构误差判定异常点。训练仅使用正常时序样本，适配工业场景中异常样本稀缺的真实痛点，配套 Gradio 可视化交互界面，可直接用于算法演示与快速验证。

## 技术栈

- 深度学习框架：PyTorch
- 核心模型：PatchTST 自编码器
- 数据处理：NumPy、Pandas
- 可视化：Matplotlib、Gradio
- 指标评估：Scikit-learn

## 数据集

支持两种数据方案，可按需选择：

1. **公开基准数据集**：NAB (Numenta Anomaly Benchmark) 中的 AWS EC2 CPU 使用率时序数据
2. **模拟生成数据集**：项目内置生成脚本，一键生成带人工异常的正弦时序数据，无需下载即可快速跑通全流程

## 目录结构
## 目录结构
```
patchtst_anomaly/
├── data/                # 数据集存放目录
├── src/
│   ├── __init__.py
│   ├── dataset.py       # 时序滑动窗口数据集构造
│   ├── patchtst.py      # PatchTST自编码器模型定义
│   ├── train.py         # 模型训练、阈值计算、权重与归一化参数保存
│   ├── evaluate.py      # 评估指标计算、最优阈值搜索
│   └── visualize.py     # 时序曲线与异常点可视化
├── weights/             # 模型权重与参数保存目录
├── gen_data.py          # 模拟数据集生成脚本
├── app.py               # Gradio 可视化交互界面
├── requirements.txt     # 项目依赖清单
└── README.md
```


## 环境配置

### 1. 创建 Conda 环境

```
conda create -n patchtst_anomaly python=3.10 -y
conda activate patchtst_anomaly
```

### 2. 安装 PyTorch（推荐清华镜像加速）

GPU 版本（CUDA 12.1）：

```
pip install torch torchvision torchaudio --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu121
```

无 GPU 可安装 CPU 版本：将链接后缀替换为 `cpu` 即可。

### 3. 安装项目依赖

```
pip install -r requirements.txt
```

## 快速开始

### 方式一：模拟数据集（推荐快速跑通）

1. 生成带异常的模拟时序数据

```
python gen_data.py
```

2. 训练模型（自动计算判定阈值，保存权重与归一化参数）

```
python -m src.train
```

3. 启动可视化交互界面

```
python app.py
```

启动后浏览器访问 `http://127.0.0.1:7860` 即可使用。

### 方式二：NAB 真实数据集

1. 下载 `ec2_cpu_utilization_5f5533.csv`，放入 `data/` 目录
2. 确认 `src/train.py` 中数据读取路径匹配
3. 执行训练与启动界面，步骤同上

## 核心原理

1. **Patch 分块编码**：将长时序切分为固定长度的 Patch 块，通过线性映射得到 Patch 嵌入，叠加位置编码后输入 Transformer，大幅降低自注意力计算复杂度，同时保留时序局部与全局依赖。
2. **自编码器重构**：编码器压缩时序特征，解码器还原原始序列；模型仅在正常数据上训练，学习正常时序的分布模式。
3. **异常判定逻辑**：计算输入序列与重构序列的 MSE 重构误差；基于训练集误差的 `均值+3σ` 统计规则确定判定阈值，误差超过阈值则识别为异常。

## 界面功能

- 支持逗号分隔时序数据输入，一键检测异常
- 实时输出重构误差、判定阈值与最终检测结果
- 可视化展示原始序列与重构序列对比曲线，直观呈现模型重构效果
- 误差区域半透明填充标注，量化异常程度

## 进阶优化方向

- 阈值优化：基于验证集真实标签搜索 F1 值最优的判定阈值
- 模型升级：支持多变量时序输入、注意力权重可视化
- 工程扩展：新增 CSV 文件批量上传检测、异常时段高亮标注
- 基线对比：补充 LSTM-AE、孤立森林等模型的对比实验

## 注意事项

- 模型权重文件同时保存了训练集均值、标准差与判定阈值，推理时自动加载，无需额外配置
- 适配 PyTorch 2.6+ 版本的 `weights_only` 安全加载机制
- 窗口长度、Patch 大小、隐藏层维度等超参数可根据具体业务场景调整
# DDPM 与 Flow Matching 的少步生成实验

云南大学 2026 秋《最优化技术》课程项目 · 第 13 组 · 选题三

本项目比较去噪扩散模型（DDPM）、独立配对的条件流匹配（I-CFM）与使用小批量最优传输配对的 OT-CFM。在限制网络调用次数（NFE）时，我们分别考察配对方式、训练时间采样、积分器和推理时间网格对生成质量及计算成本的影响。

## 环境与数据

使用 Linux 和 Bash。原实验采用 Python 3.11.18、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、NumPy 2.4.6、SciPy 1.17.1，运行在单张 NVIDIA RTX 5090 上。请根据本机驱动选择匹配的 PyTorch 和 torchvision 版本。完整训练建议使用支持 BF16 的 CUDA 显卡。

```bash
git clone https://github.com/anling123/DDPM-Flow-Matching-Optimization.git
cd DDPM-Flow-Matching-Optimization
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

二维棋盘格与八高斯数据由程序生成。Fashion-MNIST 通过 torchvision 获取，默认存放在 data/ 下。首次下载需要网络连接，已有数据可以用 DATA_DIR 指定根目录。公开仓库不包含数据集、训练权重或原始实验记录。

## 运行

先进行环境检查，再选择需要的实验。快速测试会覆盖 results_smoke/ 中的同名结果，正式实验默认写入 results/。运行前请备份需要保留的结果。

```bash
bash run_all_5090.sh --preflight
bash run_all_5090.sh --smoke
```

正式实验可运行以下命令之一。统一入口即使指定二维任务也会执行包含图像数据检查的预检。

```bash
bash run_all_5090.sh                # 两个任务及结果汇总
bash run_all_5090.sh --2d-only      # 仅训练与评估二维模型
bash run_all_5090.sh --fmnist-only  # 先训练评估用特征网络，再训练图像生成模型
```

仅运行二维实验且不需要检查服饰数据时，可直接执行以下命令。

```bash
python scripts/train_eval_2d.py --config configs/toy2d.json --out-dir results
```

已有完整运行记录时，在项目根目录下执行以下命令可重新生成汇总表和图。结果目录需包含 raw_logs/ 与 artifacts/。

```bash
python scripts/summarize_and_plot.py --out-dir results
```

## 代码与报告的对应关系

| 实验环节 | 文件 | 核对内容 |
| --- | --- | --- |
| DDPM 与 DDIM | [ddpm.py](src/algorithms/ddpm.py) | 加噪、两类噪声预测损失及采样 |
| 流匹配与配对 | [flow_matching.py](src/algorithms/flow_matching.py) | 代价矩阵、线性指派、时间采样、速度回归与积分 |
| 二维与图像训练 | [二维](scripts/train_eval_2d.py) · [图像](scripts/train_eval_fmnist.py) | 训练循环、调用预算与评估 |
| 特征提取 | [train_classifier_fmnist.py](scripts/train_classifier_fmnist.py) | 服饰分类特征网络 |
| 评价指标 | [点云](src/metrics/eval_2d.py) · [图像](src/metrics/eval_image.py) | 经验 W₂、MMD、领域内 FID/KID 及类别熵 |
| 实验配置 | [二维](configs/toy2d.json) · [图像](configs/fashion_mnist.json) | 超参数、随机种子与采样方法 |

## 如何解读比较结果

- 固定三个训练种子 42、123、2026。二维实验采用两种数据分布、五种训练配置，图像实验采用四种训练配置，共 42 次生成模型训练。
- OT-CFM 以平方欧氏距离为代价，在每个 256 样本的分块内调用 SciPy 的 linear_sum_assignment 求解一对一匹配。该版本使用改进型 Jonker–Volgenant 算法。生成阶段不再求解指派。
- NFE 统计实际网络前向调用次数。Euler、Heun、RK4 每步分别调用 1、2、4 次。比较时应检查评估记录中的 nfe_used。
- 图像指标使用在 Fashion-MNIST 上训练的特征网络。只有在特征网络与样本数等设置一致时，领域内 FID 才适合横向比较。


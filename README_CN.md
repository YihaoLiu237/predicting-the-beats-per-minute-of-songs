[English](README.md) · **简体中文**

# Kaggle 歌曲 BPM 预测

用 9 项音频特征估计歌曲每分钟的节拍数。这个项目研究一个实际问题：当模型之间的 RMSE 差距只有千分之一时，怎样判断一次改进是否值得保留？

[可运行 Notebook](notebooks/bpm.ipynb) · [实验索引](results/README.md) · [提交记录](submissions/README.md) · [Kaggle 社区赛](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs)

## 主要发现

在同一套五折划分下，残差树把训练折均值基线的整体 RMSE 从 **26.468078** 降至 **26.457492**，相对改善约 **0.040%**。公开榜上，三个已提交版本中表现最好的是 v2。两个评估使用不同的样本，应在同一列内比较。

| 方案 | 整体 OOF RMSE ↓ | 历史 Public RMSE ↓ |
|---|---:|---:|
| 训练折均值 | 26.468078 | — |
| v2 · 四模型加权 | 26.458494 | **26.3853047973** |
| v3 · 调整 LightGBM | 26.458215 | 26.3856591915 |
| Residual · v3 加残差树 | **26.457492** | 26.3858536632 |

![相对训练折均值的 RMSE 降幅，条形越长表示改善越大](docs/model_progress.png)

### 哪些实验改变了判断？

1. **频次编码**。对每个原始值统计它在训练折内出现的比例，未见值记零。直方图梯度提升模型加入这九列后，在五折中都降低了误差。
2. **模型融合**。v2 对 HistGradientBoosting 和 LightGBM 各赋 35% 权重，对 CatBoost 和 XGBoost 各赋 15%。v3 仅调整 LightGBM 的学习率、轮数、叶节点最小样本量和 L2。详见[版本核对](cv_report.md)。
3. **残差学习**。外层训练集内部再分三折，用内层折外预测生成残差标签。第二层浅树学习纠正 v3 的误差。两套划分共十折均有改善，[Ridge 修正](residual_report.md)没有同样的效果。
4. **排名反转**。在约 34,944 首歌的配对重采样中，完整重现公开榜排序的频率为 5.1% 和 7.4%。这是固定预测下的[抽样敏感性分析](bootstrap_report.md)。两套划分复用同一批歌曲，多次试验也使用过相同折，不能据此预测私榜名次。

## 从零复现

在 Apple Silicon Mac、Python 3.12、CPU 环境验证。先从[比赛数据页](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs/data)取得文件。将 train.csv、test.csv 和 sample_submission.csv 一起放在根目录，或一起放入 data/。只要存在 data/，脚本就优先使用该目录。训练集 524,164 行，测试集 174,722 行。目标列为 BeatsPerMinute，id 仅用于对齐。

在项目根目录执行以下命令。已有本项目 .venv 时可以跳过第一行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-notebook.txt
sh run_notebook.sh
```

这条路径只需要原始 CSV 和项目代码。它执行并保存 Notebook，重训均值基线、v2、v3 和残差树，输出逐折及整体 RMSE，不读历史预测，不生成提交。默认命令使用项目虚拟环境及 macOS OpenMP 库路径。也可在编辑器中选用相同内核运行。

### 快速探索与完整实验

```bash
.venv/bin/python eda.py
.venv/bin/python cv.py
.venv/bin/python scripts/chart.py
```

前两条分别生成 [EDA 报告](eda/report.html) 和根目录的五折基准成绩。第三条从 results/ 的历史快照重建上图。图中整体 RMSE 按各折样本数加权平均平方误差后开方，与部分早期脚本直接报告的折均值略有不同。

| 路径 | 用途 |
|---|---|
| notebooks/ | 可执行的完整案例 |
| scripts/ | 笔记本执行器与图表生成器 |
| results/ | 20 张聚合结果表的历史快照与实验导航 |
| docs/、eda/ | 对比图、探索报告与分箱明细 |
| submissions/ | 本地提交文件清单、分数及指纹 |
| 根目录 | 既有训练和验证入口、实验报告及运行产物，保留原相对路径 |

原始数据、逐行预测和提交 CSV 均留在本地。旧训练入口可能覆盖同名输出，详见[提交清单](submissions/README.md)。本项目没有自动提交步骤。

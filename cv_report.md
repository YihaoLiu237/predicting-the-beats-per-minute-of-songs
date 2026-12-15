# BPM 两版复跑与等权混合

**保留公开榜最佳 submission_v2.csv。** 50/50 混合只在第 5 折胜过 v3，整体 OOF 未同时优于两版，未生成 submission_blend.csv。未上传 Kaggle。

## 版本证据

本地没有把分数绑定到文件的提交日志。2026-12-15 只读查看 [Kaggle 提交记录](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs/submissions)，核对了两个文件名与 Public Score。以下配置经本地全量训练逐行复现。

| 文件 | Public Score | 本地证据 |
|---|---:|---|
| submission_v2.csv | 26.3853047973 | ensemble.py 和 ensemble_results.csv 的 weighted 行 |
| submission_v3.csv | 26.3856591915 | tune_cv.py、tune_results.csv 和 tune_check.csv 的 v2 / regularized 行 |

seed_cv.py、value_cv.py 也能写出同名 v3，因此另用全部训练数据重训。两版各 174,722 条测试预测与对应本地 CSV 最大绝对差均为 0。两文件列名 id,BeatsPerMinute、行数、唯一 ID 和顺序与模板吻合，预测全部有限。线上核实到文件名和分数，未下载线上文件作字节比对。

## 配置与运行

在项目 .venv 中实际运行 `sh run_compare.sh`，入口为 compare_cv.py。两版均使用 9 项原特征和 9 项精确取值频率，不使用 ID。HistGradientBoosting、LightGBM 各占 35%，CatBoost、XGBoost 各占 15%。模型定义见 model_cv.py 和 tune_cv.py。

仅 LightGBM 不同。两版叶数均为 15，v2 到 v3 的迭代次数从 80 改为 120，学习率从 0.08 改为 0.05，最小叶样本数从 20 改为 200，L2 从 0 改为 20。

全量复现后重新运行 KFold，5 折、打乱、划分与模型种子均为 42。每折仅用训练部分建立频率表，未见值编码为 0。每折重新训练三种共享模型及两种 LightGBM，共 25 次拟合，另有全量核对 5 次。未复用历史 OOF 或全量模型。每条训练记录只验证一次。两版预测先逐行取算术平均，再算混合 RMSE。整体 OOF 对所有行的平方误差取均值再开方。旧实验报告的折均值与此略有不同。此前在同一划分上选过参数，本次属于复现，无法替代独立测试。

## RMSE

| 折 | 样本数 | v2 | v3 | 50/50 |
|---|---:|---:|---:|---:|
| 1 | 104833 | 26.4379488341 | 26.4375984143 | 26.4377096222 |
| 2 | 104833 | 26.4816923774 | 26.4812619371 | 26.4814222908 |
| 3 | 104833 | 26.5239768264 | 26.5237308759 | 26.5237941538 |
| 4 | 104833 | 26.4426381445 | 26.4422709224 | 26.4423952524 |
| 5 | 104832 | 26.4060568671 | 26.4060562531 | 26.4059964634 |
| 整体 OOF | 524164 | 26.4584938882 | 26.4582148602 | 26.4582947871 |

逐行结果保存在 compare_oof.npz，含 id、fold、target、names 和 predictions。混合版整体 RMSE 比 v2 低 0.0001991011，比 v3 高 0.0000799269。

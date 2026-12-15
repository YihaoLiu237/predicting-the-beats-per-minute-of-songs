# 实验索引

这里保存整理时的聚合结果。根目录旧脚本重跑后写入根目录，不会刷新这里的快照。各表的 mean_rmse 通常是折均值，overall_oof 或 OOF 行才是汇总所有预测计算的 RMSE。

| 主题 | 结果 |
|---|---|
| 起点 | [基线](cv_results.csv) · [特征消融](feature_results.csv) · [模型比较](model_results.csv) |
| v2 | [融合](ensemble_results.csv) · [预测相关](prediction_correlations.csv) · [自动权重](weight_results.csv) · [收缩](shrinkage_results.csv) |
| 稳健性 | [模型种子](seed_results.csv) · [精度与高频值](value_results.csv) · [重复划分](repeat_results.csv) |
| v3 | [单模型参数](tune_single.csv) · [融合参数](tune_results.csv) · [换折复查](tune_check.csv) |
| 新增模型 | [分组误差](group_errors.csv) · [分组融合](group_results.csv) · [MLP](mlp_results.csv) |
| 残差与排序 | [划分 42](residual_results.csv) · [划分 137](residual_results_137.csv) · [重采样](bootstrap_results.csv) · [比例扫描](blend_residual_results.csv) |

## 本地扩展实验

已有本地 v2 和 v3 提交文件时，按下列顺序可重建折外预测和诊断。全新环境如仅需核心模型比较，请使用[独立 Notebook](../notebooks/bpm.ipynb)。

```bash
sh run_compare.sh
sh run_repeat.sh
sh run_residual.sh
sh run_residual.sh 137
.venv/bin/python bootstrap_cv.py
.venv/bin/python blend_residual.py
```

[两版复跑](../cv_report.md) · [重复验证](../cv_repeat.md) · [分组](../group_report.md) · [MLP](../mlp_report.md) · [残差](../residual_report.md) · [抽样](../bootstrap_report.md) · [最终融合](../blend_residual.md)

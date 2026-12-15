# 本地提交清单

CSV 保留在项目根目录，不随代码发布。以下为历史公开榜记录，未包含私榜结果。

| 文件 | 生成入口 | Public RMSE |
|---|---|---:|
| submission.csv | train.py | 未记录 |
| submission_v2.csv | run_ensemble.sh | 26.3853047973 |
| submission_v3.csv | run_tune.sh | 26.3856591915 |
| submission_residual.csv | run_residual_submit.sh | 26.3858536632 |

v2、v3 的分数来自 Kaggle 提交记录，Residual 由参赛者提供。旧训练入口可能改写同名文件，尤其是 train.py、ensemble.py 和 tune_cv.py。复现实验优先使用 run_notebook.sh。提交前可在根目录执行以下命令核对文件是否与历史版本一致。

```bash
shasum -a 256 -c submissions/SHA256SUMS
```

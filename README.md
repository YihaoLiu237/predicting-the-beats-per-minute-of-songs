**English** · [简体中文](README_CN.md)

# Predicting song tempo from nine audio features

A residual model improved local RMSE in **all 10 validation folds** across two splits. On the [Kaggle public leaderboard](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs/leaderboard), the original ensemble still scored best among the three submissions. This project examines how much confidence to place in a gain of less than 0.001 BPM.

[Executed notebook](notebooks/bpm.ipynb) · [Experiment index](results/README.md) · [Submission history](submissions/README.md) · [Competition](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs)

## Results

Lower root mean squared error (RMSE) is better. Compare scores within each column because the two evaluations use different songs.

| Model | Pooled out-of-fold RMSE, seed 42 | Public RMSE |
|---|---:|---:|
| Training-fold mean | 26.468078 | — |
| v2 · Weighted ensemble | 26.458494 | **26.3853047973** |
| v3 · Regularized LightGBM in the ensemble | 26.458215 | 26.3856591915 |
| Residual · v3 plus a shallow tree model | **26.457492** | 26.3858536632 |

The best local model reduced RMSE by 0.010586 BPM, about **0.040%** relative to predicting the training-fold mean. The chart shows the size of that gain at each stage.

![Reduction in pooled RMSE relative to the training-fold mean. Longer bars indicate larger gains.](docs/model_progress.png)

## What changed the predictions?

1. **Frequency encoding.** For each feature, count how often each value appears in the training fold and divide by the fold size. Unseen values receive zero. Adding these nine columns reduced the histogram gradient boosting model’s error in [all five folds](results/feature_results.csv).
2. **Ensembling.** In v2, HistGradientBoosting and LightGBM each carry 35% of the weight. CatBoost and XGBoost each carry 15%. In v3, only LightGBM changes, with a lower learning rate, more trees, larger minimum leaf size and stronger L2 regularization. See the [version comparison](cv_report.md).
3. **Residual learning.** Within each outer training fold, three inner folds generate predictions for songs held out of the inner fit. A shallow boosting model then learns to predict the difference between the observed BPM and those predictions. It improved on v3 across both [split 42](results/residual_results.csv) and [split 137](results/residual_results_137.csv). A Ridge correction failed to improve pooled RMSE on either split.

### How unusual was the ranking reversal?

A [paired bootstrap](bootstrap_report.md) sampled 34,944 songs with replacement per draw, roughly the size of the public evaluation set. All three models were scored on the same songs in each draw. Across 1,000 draws per split, the exact public ordering appeared **5.1%** and **7.4%** of the time.

These frequencies describe sampling variability with predictions held fixed. Both splits reuse the same songs, and earlier experiments informed model selection. The simulation cannot establish why the ranking reversed or predict the private leaderboard.

## Reproduce the comparison

Tested on an Apple Silicon Mac with Python 3.12 and CPU training. Download the [competition data](https://www.kaggle.com/competitions/predicting-the-beats-per-minute-of-songs/data). Put `train.csv`, `test.csv` and `sample_submission.csv` together in the repository root or in `data/`. If the directory exists, the scripts use it first.

The training set contains 524,164 rows and the test set contains 174,722. The target is `BeatsPerMinute`. The scripts use `id` only to align rows.

Run these commands from the repository root. Skip the first line if the project environment already exists.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-notebook.txt
sh run_notebook.sh
```

The command runs and saves the notebook, fitting the baseline, v2, v3 and residual correction from the CSV files. It prints per-fold and pooled scores without reading saved predictions or writing submissions. The launcher configures the macOS OpenMP library path. The notebook commentary and detailed reports are in Chinese.

### Explore the data and rebuild the chart

```bash
.venv/bin/python eda.py
.venv/bin/python cv.py
.venv/bin/python scripts/chart.py
```

The first two commands generate the [exploratory report](eda/report.html) and five-fold baseline scores. Open the HTML locally to view the charts. The last command rebuilds the figure from the archived results. Pooled RMSE takes the square root after averaging squared errors across all held-out rows, so it differs slightly from the mean of fold RMSEs in some early reports.

| Location | Contents |
|---|---|
| `notebooks/` | Executed end-to-end analysis |
| `scripts/` | Notebook runner and chart generator |
| `results/` | Experiment index and 20 aggregate result tables |
| `docs/` and `eda/` | Model comparison, exploratory report and bin statistics |
| `submissions/` | Historical scores and file checksums |
| Repository root | Training scripts, validation entry points and reports |

Raw data, individual predictions and submission CSVs stay local. Some older training scripts can overwrite existing outputs. Check the [submission notes](submissions/README.md) before rerunning them. No script submits to Kaggle automatically.

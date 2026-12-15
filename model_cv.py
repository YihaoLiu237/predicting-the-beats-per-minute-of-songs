"""Compare CPU regressors using identical folds and fold-local frequencies."""
import csv
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
from feature_cv import groups
from train import DATA, ROOT, SEED, header, read
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor


def models():
    common = dict(n_estimators=80, learning_rate=0.08, random_state=SEED, n_jobs=4)
    yield "HistGradientBoosting", HistGradientBoostingRegressor(
        max_iter=80, max_leaf_nodes=15, learning_rate=0.08,
        early_stopping=False, random_state=SEED)
    yield "CatBoost", CatBoostRegressor(
        iterations=80, depth=4, learning_rate=0.08, random_seed=SEED,
        thread_count=4, verbose=False, allow_writing_files=False)
    yield "LightGBM", LGBMRegressor(**common, num_leaves=15, verbosity=-1)
    yield "XGBoost", XGBRegressor(**common, max_depth=4, tree_method="hist")


def main():
    path = DATA / "train.csv"
    if header(path) != header(DATA / "test.csv") + ["BeatsPerMinute"] or header(path)[0] != "id":
        raise ValueError("Unexpected schema")
    data = read(path)
    X, y = data[:, 1:-1], data[:, -1]
    scores = {}
    for fold, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        augmented = np.column_stack([X, *groups(X, tr)["frequency"]])
        for variant, features in [("original", X), ("frequency", augmented)]:
            xt, xv = features[tr], features[val]
            for name, model in models():
                model.fit(xt, y[tr])
                pred = model.predict(xv, validate_features=False) if name == "LightGBM" else model.predict(xv)
                score = root_mean_squared_error(y[val], pred)
                scores.setdefault((name, variant), []).append(score)
                print(fold, name, variant, score, flush=True)
    ref = np.array(scores["HistGradientBoosting", "frequency"])
    with (ROOT / "model_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "features", *[f"fold{i}" for i in range(1,6)],
                         "mean_rmse", "sample_std", "gain_vs_hist_frequency", "wins_vs_hist_frequency"])
        for key, values in scores.items():
            gain = ref - values
            writer.writerow([*key, *values, np.mean(values), np.std(values, ddof=1),
                             gain.mean(), sum(gain > 0)])


if __name__ == "__main__":
    main()

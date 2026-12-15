"""Positive gains mean lower RMSE than the fold's training mean."""
import csv
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train import DATA, ROOT, SEED, header, read


def main():
    path = DATA / 'train.csv'
    columns = header(path)
    data = read(path)
    if (columns[0] != 'id' or columns[-1] != 'BeatsPerMinute'
            or data.shape[1] != len(columns) or not np.isfinite(data).all()):
        raise ValueError('Invalid training data')
    X, y = data[:, 1:-1], data[:, -1]
    models = {
        'mean': DummyRegressor(strategy='mean'),
        'ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        'hist': HistGradientBoostingRegressor(
            max_iter=80, max_leaf_nodes=15, learning_rate=0.08,
            early_stopping=False, random_state=SEED),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    seen = np.zeros(len(y), dtype=int)
    rows = []
    for fold, (tr, val) in enumerate(folds.split(X), 1):
        seen[val] += 1
        xt, xv, yt, yv = X[tr], X[val], y[tr], y[val]
        scores = []
        for model in models.values():
            pred = model.fit(xt, yt).predict(xv)
            scores.append(root_mean_squared_error(yv, pred))
        gains = [scores[0] - score for score in scores[1:]]
        rows.append([fold, len(val), *scores, *gains])
        print(*rows[-1], flush=True)
    if not np.all(seen == 1):
        raise ValueError('Each song must be validated exactly once')
    metrics = np.array(rows)[:, 2:]
    rows.extend([['mean', '', *metrics.mean(axis=0)],
                 ['sample_std', '', *metrics.std(axis=0, ddof=1)]])
    with (ROOT / 'cv_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fold', 'validation_n', *[f'{m}_rmse' for m in models],
                         'ridge_gain', 'hist_gain'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()

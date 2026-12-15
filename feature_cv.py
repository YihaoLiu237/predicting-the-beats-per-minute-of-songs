"""Compare six feature groups against the original nine features."""
import csv
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold

from train import DATA, ROOT, SEED, header, read


def groups(X, tr):
    rhythm, loud, vocal, acoustic, _, _, mood, ms, energy = X.T
    seconds = ms / 1000
    ratio = np.divide(vocal, acoustic, out=np.zeros_like(vocal), where=acoustic != 0)
    bins = []
    for col in (ms, loud):
        cuts = np.unique(np.quantile(col[tr], np.arange(1, 10) / 10))
        bins.append(np.searchsorted(cuts, col, side="right"))
    frequencies = []
    for col in X.T:
        # Equal endpoints give frequency zero for unseen validation values.
        ordered = np.sort(col[tr])
        counts = np.searchsorted(ordered, col, "right") - np.searchsorted(ordered, col)
        frequencies.append(counts / len(tr))
    return {
        "duration": [seconds, np.log1p(seconds)],
        "interaction": [rhythm * energy],
        "ratio": [ratio],
        "squares": [mood ** 2, energy ** 2],
        "bins": bins,
        "frequency": frequencies,
    }


def main():
    path = DATA / "train.csv"
    expected = ("id RhythmScore AudioLoudness VocalContent AcousticQuality InstrumentalScore "
                "LivePerformanceLikelihood MoodScore TrackDurationMs Energy BeatsPerMinute")
    if header(path) != expected.split():
        raise ValueError("Unexpected training columns")
    data = read(path)
    X, y = data[:, 1:-1], data[:, -1]
    scores = {}
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (tr, val) in enumerate(folds.split(X), 1):
        extra = groups(X, tr)
        experiments = {"original": [], **extra, "all": sum(extra.values(), [])}
        for name, cols in experiments.items():
            features = np.column_stack([X, *cols]) if cols else X
            if not np.isfinite(features).all():
                raise ValueError(name)
            model = HistGradientBoostingRegressor(
                max_iter=80, max_leaf_nodes=15, learning_rate=0.08,
                early_stopping=False, random_state=SEED)
            model.fit(features[tr], y[tr])
            score = root_mean_squared_error(y[val], model.predict(features[val]))
            scores.setdefault(name, []).append(score)
            print(fold, name, score, flush=True)
    baseline = np.array(scores["original"])
    with (ROOT / "feature_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "fold1", "fold2", "fold3", "fold4", "fold5",
                         "mean_rmse", "rmse_std", "mean_gain", "gain_std", "wins"])
        for name, values in scores.items():
            gain = baseline - values
            writer.writerow([name, *values, np.mean(values), np.std(values, ddof=1),
                             gain.mean(), gain.std(ddof=1), sum(gain > 0)])


if __name__ == "__main__":
    main()

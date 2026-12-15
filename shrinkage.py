"""Compare fixed shrinkage factors on the stored v2 validation folds."""
import csv
import numpy as np
from train import ROOT

def main():
    with np.load(ROOT / 'oof.npz') as data:
        y, folds = data['target'], data['fold']
        weights = dict(HistGradientBoosting=.35, CatBoost=.15, LightGBM=.35, XGBoost=.15)
        pred = data['predictions'] @ [weights[name] for name in data['names']]
    with (ROOT / 'ensemble_results.csv').open() as f:
        ref = next(row for row in csv.DictReader(f) if row['scheme'] == 'weighted')
    scores = {}
    for factor in (1., .99, .975, .95, .9, .8, .5, 0.):
        values = []
        for k in range(1, 6):
            val = folds == k
            mean = y[~val].mean()
            p = mean + factor * (pred[val] - mean)
            values.append(np.sqrt(np.mean((p - y[val])**2)))
        scores[factor] = np.array(values)
    np.testing.assert_allclose(scores[1.], [float(ref[f'fold{k}']) for k in range(1,6)],
                               rtol=0, atol=1e-10)
    with (ROOT / 'shrinkage_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['prediction_weight', *[f'fold{k}' for k in range(1,6)],
                         'mean_rmse', 'gain_vs_v2', 'wins'])
        for factor, values in scores.items():
            gain = scores[1.] - values
            writer.writerow([factor, *values, values.mean(), gain.mean(), sum(gain > 0)])
            print(factor, values.mean(), sum(gain > 0))

if __name__ == '__main__':
    main()

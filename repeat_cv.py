"""Repeat the paired comparison, changing only split seeds."""
import csv
from compare_cv import fit_pair
from train import ROOT, DATA, SEED, read
from sklearn.model_selection import KFold
import numpy as np

SEEDS = (137, 731, 3407)


def main():
    data = read(DATA/'train.csv')
    X, y = data[:, 1:-1], data[:, -1]
    rows, errors, predictions, folds = [], [], [], []
    for seed in SEEDS:
        fold = np.zeros(len(y), dtype=np.int8)
        pair = np.full((len(y), 2), np.nan)
        for k, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X), 1):
            if fold[val].any():
                raise ValueError('Repeated validation rows')
            pair[val] = fit_pair(X[tr], y[tr], X[val])
            fold[val] = k
            print(seed, k, flush=True)
        if not fold.all() or not np.isfinite(pair).all():
            raise ValueError('Incomplete OOF')
        p = np.column_stack([pair, pair.mean(axis=1)])
        sq = (p - y[:, None])**2
        for k in range(1, 6):
            rows.append([seed, k, sum(fold == k), *np.sqrt(sq[fold == k].mean(axis=0))])
        rows.append([seed, 'OOF', len(y), *np.sqrt(sq.mean(axis=0))])
        print(rows[-1], flush=True)
        errors.append(sq.mean(axis=0))
        predictions.append(p)
        folds.append(fold)
    pooled = np.sqrt(np.mean(errors, axis=0))
    rows.append(['pooled', 'OOF', len(y)*len(SEEDS), *pooled])
    print(rows[-1])
    with (ROOT/'repeat_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split_seed','fold','n','v2','v3','blend'])
        writer.writerows(rows)
    np.savez(ROOT/'repeat_oof.npz', id=data[:,0], target=y, seeds=SEEDS,
             model_seed=SEED, fold=folds, predictions=predictions, names=['v2','v3','blend'])


if __name__ == '__main__':
    main()

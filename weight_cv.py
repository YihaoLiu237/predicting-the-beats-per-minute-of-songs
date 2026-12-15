"""Nested CV for nonnegative blend weights summing to one."""
import csv
from model_cv import models
from train import ROOT, DATA, read, SEED
from feature_cv import groups
from sklearn.model_selection import KFold
import numpy as np
from scipy.optimize import minimize


def optimize(p, y):
    # Remove the row mean from both sides for numerical conditioning.
    center = p.mean(axis=1)
    x = p - center[:, None]
    gram = x.T @ x / len(y)
    rhs = x.T @ (y - center) / len(y)
    n = p.shape[1]
    result = minimize(lambda w: w @ gram @ w - 2 * rhs @ w,
                      np.full(n, 1/n), jac=lambda w: 2*(gram @ w - rhs),
                      bounds=[(0, 1)]*n, method='SLSQP',
                      constraints={'type':'eq', 'fun':lambda w: w.sum()-1},
                      options={'ftol':1e-12})
    if not result.success or abs(result.x.sum()-1)>1e-8:
        raise ValueError(result.message)
    return result.x


def inner_weights(X, y):
    p = np.full((len(y), 4), np.nan)
    for tr, val in KFold(3, shuffle=True, random_state=SEED).split(X):
        features = np.column_stack([X, *groups(X, tr)['frequency']])
        xt, xv = features[tr], features[val]
        for j, (_, model) in enumerate(models()):
            p[val, j] = model.fit(xt, y[tr]).predict(xv)
    if not np.isfinite(p).all():
        raise ValueError('Missing inner predictions')
    return optimize(p, y)


def main():
    data = read(DATA/'train.csv')
    X, y = data[:, 1:-1], data[:, -1]
    names = list(dict(models()))
    with np.load(ROOT/'oof.npz') as d:
        np.testing.assert_array_equal(d['id'], data[:, 0])
        np.testing.assert_array_equal(d['target'], y)
        np.testing.assert_array_equal(d['names'], names)
        folds, p = d['fold'], d['predictions']
    with (ROOT/'ensemble_results.csv').open() as f:
        ref = next(r for r in csv.DictReader(f) if r['scheme']=='weighted')
    fixed = np.array([float(ref[n]) for n in names])
    rows = []
    for k, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        np.testing.assert_array_equal(val, np.flatnonzero(folds == k))
        base = np.sqrt(np.mean((y[val]-p[val]@fixed)**2))
        np.testing.assert_allclose(base, float(ref[f'fold{k}']), atol=1e-10, rtol=0)
        w = inner_weights(X[tr], y[tr])
        score = np.sqrt(np.mean((y[val]-p[val]@w)**2))
        rows.append([k, *w, base, score, base-score])
        print(k, w, base-score, flush=True)
    with (ROOT/'weight_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fold', *names, 'v2_rmse', 'optimized_rmse', 'gain'])
        writer.writerows(rows)
        writer.writerow(['mean', *np.mean(rows, axis=0)[1:]])
    print('Mean', np.mean(rows, axis=0)[1:])


if __name__ == '__main__':
    main()

"""Evaluate decimal precision and common-value flags against v2."""
import csv
from decimal import Decimal

from seed_cv import predict, models
from feature_cv import groups
from train import ROOT, DATA, read, header, SEED
from sklearn.model_selection import KFold
import numpy as np


def digits(path):
    # Parse the original strings, including trailing zeros and scientific notation.
    with path.open() as f:
        rows = csv.reader(f)
        next(rows)
        values = (Decimal(s) for row in rows for s in row[1:10])
        pairs = ((max(0, -t.exponent), t.digits[-1]) for t in
                 (v.as_tuple() for v in values))
        return np.fromiter((i for pair in pairs for i in pair), dtype=np.int16).reshape(-1, 18)


def blocks(X, tr, precision):
    freq = np.column_stack(groups(X, tr)['frequency'])
    common = freq >= 0.001
    return dict(base=np.column_stack([X, freq]), precision=precision,
                common=np.column_stack([common, common.sum(axis=1)]))


def matrix(parts, name):
    keys = name.split('+')
    return np.column_stack([parts['base'], *(parts[k] for k in keys)])


def submit(X, y, precision, name, weights):
    test, sample = DATA/'test.csv', DATA/'sample_submission.csv'
    columns = header(sample)
    if columns != ['id','BeatsPerMinute'] or header(DATA/'train.csv') != header(test)+columns[1:]:
        raise ValueError('Schema mismatch')
    unseen, template = read(test), read(sample)
    ids = template[:, 0]
    if not np.array_equal(ids, unseen[:, 0]) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid IDs')
    parts = blocks(np.vstack([X, unseen[:, 1:]]), np.arange(len(y)),
                   np.vstack([precision, digits(test)]))
    features = matrix(parts, name)
    preds = predict(features[:len(y)], y, features[len(y):], SEED) @ weights
    out = ROOT/'submission_v3.csv'
    temp = out.with_suffix('.csv.tmp')
    expected = np.column_stack([ids, preds])
    np.savetxt(temp, expected, delimiter=',', fmt=['%d','%.17g'], header=','.join(columns), comments='')
    saved = read(temp)
    if (header(temp) != columns or saved.shape != template.shape or
            not np.isfinite(saved).all() or not np.array_equal(saved, expected)):
        raise ValueError('Invalid submission')
    temp.replace(out)
    print('Verified', name, out, len(saved))


def main():
    path = DATA/'train.csv'
    if len(header(path)) != 11 or header(path)[-1] != 'BeatsPerMinute':
        raise ValueError('Unexpected columns')
    data = read(path)
    X, y = data[:, 1:-1], data[:, -1]
    precision = digits(path)
    names = list(dict(models()))
    with (ROOT/'ensemble_results.csv').open() as f:
        ref = next(row for row in csv.DictReader(f) if row['scheme']=='weighted')
    weights = np.array([float(ref[n]) for n in names])
    with np.load(ROOT/'oof.npz') as d:
        np.testing.assert_array_equal(d['names'], names)
        np.testing.assert_array_equal(d['target'], y)
        np.testing.assert_array_equal(d['id'], data[:, 0])
        folds, original = d['fold'], d['predictions']
    scores = {n: [] for n in ('v2','precision','common','precision+common')}
    for k, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        np.testing.assert_array_equal(val, np.flatnonzero(folds == k))
        parts = blocks(X, tr, precision)
        for name in scores:
            if name == 'v2':
                p = original[val]
            else:
                features = matrix(parts, name)
                p = predict(features[tr], y[tr], features[val], SEED)
            score = np.sqrt(np.mean((p @ weights - y[val])**2))
            if name == 'v2':
                np.testing.assert_allclose(score, float(ref[f'fold{k}']), atol=1e-10, rtol=0)
            scores[name].append(score)
            print(k, name, score, flush=True)
    eligible = []
    with (ROOT/'value_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant', *[f'fold{k}' for k in range(1,6)], 'mean_rmse', 'gain', 'wins'])
        for name, values in scores.items():
            gain = np.array(scores['v2']) - values
            if not np.isfinite(gain).all():
                raise ValueError(name)
            wins = sum(gain > 0)
            writer.writerow([name, *values, np.mean(values), gain.mean(), wins])
            if gain.mean() > 0 and wins >= 4:
                eligible.append(name)
    if eligible:
        best = min(eligible, key=lambda n: np.mean(scores[n]))
        submit(X, y, precision, best, weights)


if __name__ == '__main__':
    main()

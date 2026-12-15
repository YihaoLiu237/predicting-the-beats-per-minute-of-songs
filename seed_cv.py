"""Keep the v2 split seed fixed and vary only model seeds."""
import csv
from model_cv import models
from feature_cv import groups
from train import ROOT, DATA, read, header, SEED
from sklearn.model_selection import KFold
import numpy as np

SEEDS = (42, 2025, 3407)


def predict(xt, y, xv, seed):
    columns = []
    for name, model in models():
        key = 'random_seed' if name == 'CatBoost' else 'random_state'
        model.set_params(**{key: seed})
        columns.append(model.fit(xt, y).predict(xv))
    return np.column_stack(columns)


def submit(X, y, weights):
    test, sample = DATA/'test.csv', DATA/'sample_submission.csv'
    columns = header(sample)
    if columns != ['id','BeatsPerMinute'] or header(DATA/'train.csv') != header(test)+columns[1:]:
        raise ValueError('Schema mismatch')
    unseen, template = read(test), read(sample)
    ids = template[:, 0]
    if not np.array_equal(ids, unseen[:, 0]) or len(np.unique(ids)) != len(ids):
        raise ValueError('Invalid IDs')
    combined = np.vstack([X, unseen[:, 1:]])
    features = np.column_stack([combined, *groups(combined, np.arange(len(y)))['frequency']])
    preds = np.mean([predict(features[:len(y)], y, features[len(y):], s) @ weights
                     for s in SEEDS], axis=0)
    out = ROOT/'submission_v3.csv'
    temp = out.with_suffix('.csv.tmp')
    expected = np.column_stack([ids, preds])
    np.savetxt(temp, expected, delimiter=',', fmt=['%d','%.17g'], header=','.join(columns), comments='')
    saved = read(temp)
    if (header(temp) != columns or saved.shape != template.shape or
            not np.isfinite(saved).all() or not np.array_equal(saved, expected)):
        raise ValueError('Submission validation failed')
    temp.replace(out)
    print('Verified', out, len(saved))


def main():
    data = read(DATA/'train.csv')
    X, y = data[:, 1:-1], data[:, -1]
    names = list(dict(models()))
    with np.load(ROOT/'oof.npz') as d:
        np.testing.assert_array_equal(d['names'], names)
        np.testing.assert_array_equal(d['target'], y)
        np.testing.assert_array_equal(d['id'], data[:, 0])
        folds, original = d['fold'], d['predictions']
    with (ROOT/'ensemble_results.csv').open() as f:
        ref = next(row for row in csv.DictReader(f) if row['scheme']=='weighted')
    weights = np.array([float(ref[n]) for n in names])
    rows = []
    changes = np.zeros((2, len(names)))
    for k, (tr, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(X), 1):
        np.testing.assert_array_equal(val, np.flatnonzero(folds == k))
        features = np.column_stack([X, *groups(X, tr)['frequency']])
        xt, xv = features[tr], features[val]
        p = [original[val]] + [predict(xt, y[tr], xv, s) for s in SEEDS[1:]]
        changes += np.sum(np.abs(np.array(p[1:])-p[0]), axis=1)
        blends = [a @ weights for a in p]
        blends.append(np.mean(blends, axis=0))
        scores = np.sqrt(np.mean((np.array(blends)-y[val])**2, axis=1))
        np.testing.assert_allclose(scores[0], float(ref[f'fold{k}']), atol=1e-10, rtol=0)
        rows.append([*scores, scores[0]-scores[-1]])
        print(k, scores, rows[-1][-1], flush=True)
    rows = np.array(rows)
    if not np.isfinite(rows).all():
        raise ValueError('Invalid scores')
    with (ROOT/'seed_results.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['fold', *SEEDS, 'average_prediction_rmse', 'gain_vs_v2'])
        for i, row in enumerate(rows, 1):
            writer.writerow([i, *row])
        writer.writerow(['mean', *rows.mean(axis=0)])
    print(names, 'Mean absolute changes vs 42', changes/len(y), 'Mean scores', rows.mean(axis=0))
    if rows[:, -1].mean() > 0 and sum(rows[:, -1] > 0) >= 4:
        submit(X, y, weights)


if __name__ == '__main__':
    main()

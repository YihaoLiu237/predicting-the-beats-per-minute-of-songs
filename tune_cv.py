"""Small CPU grid. Recheck the winning blend on a second partition."""
import csv
from itertools import product
from model_cv import models
from train import DATA, ROOT, SEED, header, read
from feature_cv import groups
import numpy as np
from sklearn.model_selection import KFold

# leaves, minimum leaf size, L2, learning rate, iterations
GRID = {'v2': (15,20,0,.08,80), 'small': (7,100,5,.06,100),
        'regularized': (15,200,20,.05,120), 'slow': (15,50,2,.04,160)}
H, C, L, XGB = list(dict(models()))


def build(name, key):
    model = dict(models())[name]
    if key == 'v2':
        return model
    leaves, size, penalty, rate, rounds = GRID[key]
    if name == H:
        return model.set_params(max_leaf_nodes=leaves, min_samples_leaf=size,
                                l2_regularization=penalty, learning_rate=rate, max_iter=rounds)
    return model.set_params(num_leaves=leaves, min_child_samples=size,
                            reg_lambda=penalty, learning_rate=rate, n_estimators=rounds)


def predict(keys, xt, y, xv):
    return {key: build(*key).fit(xt, y).predict(xv).astype(float) for key in keys}


def blend(p, pair):
    return .35*p[H,pair[0]] + .15*p[C,'v2'] + .35*p[L,pair[1]] + .15*p[XGB,'v2']


def evaluate(X, y, pairs, seed, cache=None):
    keys = [(n, k) for n, i in [(H,0),(L,1)] for k in GRID if any(a[i]==k for a in pairs)]
    keys += [(C,'v2'), (XGB,'v2')]
    scores = {pair: [] for pair in pairs}
    single = {key: [] for key in keys if key[0] in (H,L)}
    for k,(tr,val) in enumerate(KFold(5, shuffle=True, random_state=seed).split(X),1):
        f = np.column_stack([X, *groups(X,tr)['frequency']])
        p = {}
        if cache is not None:
            folds, oof = cache
            np.testing.assert_array_equal(np.flatnonzero(folds==k), val)
            p.update({(n,'v2'): oof[val,i] for i,n in enumerate(dict(models()))})
        p.update(predict([key for key in keys if key not in p], f[tr], y[tr], f[val]))
        for pair in pairs:
            scores[pair].append(np.sqrt(np.mean((y[val]-blend(p,pair))**2)))
        for key in single:
            single[key].append(np.sqrt(np.mean((y[val]-p[key])**2)))
        print(seed, k, flush=True)
    return scores,single


def save(file, scores, labels):
    with (ROOT/file).open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow([*labels, *[f'fold{i}' for i in range(1,6)],'mean','gain','wins'])
        for pair, values in sorted(scores.items(),key=lambda item: np.mean(item[1])):
            ref = ('v2','v2') if labels[0]=='hist' else (pair[0],'v2')
            gain = np.array(scores[ref])-values
            if not np.isfinite(gain).all():
                raise ValueError(pair)
            writer.writerow([*pair,*values,np.mean(values),gain.mean(),sum(gain>0)])


def submit(X,y,pair):
    test, sample = DATA/'test.csv', DATA/'sample_submission.csv'
    columns = header(sample)
    if columns != ['id','BeatsPerMinute'] or header(DATA/'train.csv') != header(test)+columns[1:]:
        raise ValueError('Schema mismatch')
    unseen, template = read(test), read(sample)
    ids = template[:,0]
    if not np.array_equal(ids,unseen[:,0]) or len(np.unique(ids))!=len(ids):
        raise ValueError('Invalid IDs')
    both = np.vstack([X,unseen[:,1:]])
    f = np.column_stack([both,*groups(both,np.arange(len(y)))['frequency']])
    keys = [(H,pair[0]),(L,pair[1]),(C,'v2'),(XGB,'v2')]
    pred = blend(predict(keys,f[:len(y)],y,f[len(y):]),pair)
    out = ROOT/'submission_v3.csv'
    temp = out.with_suffix('.csv.tmp')
    expected = np.column_stack([ids,pred])
    np.savetxt(temp,expected,delimiter=',',fmt=['%d','%.17g'],header=','.join(columns),comments='')
    saved = read(temp)
    if (header(temp)!=columns or saved.shape!=template.shape or not np.isfinite(saved).all()
            or not np.array_equal(saved,expected)):
        raise ValueError('Submission mismatch')
    temp.replace(out)
    print('Verified',out,len(saved))


def main():
    data = read(DATA/'train.csv')
    X,y = data[:,1:-1],data[:,-1]
    with np.load(ROOT/'oof.npz') as d:
        for key, value in [('names',list(dict(models()))),('id',data[:,0]),('target',y)]:
            np.testing.assert_array_equal(d[key],value)
        scores,single = evaluate(X,y,list(product(GRID,repeat=2)),SEED,(d['fold'],d['predictions']))
    base = ('v2','v2')
    with (ROOT/'ensemble_results.csv').open() as f:
        ref = next(r for r in csv.DictReader(f) if r['scheme']=='weighted')
    np.testing.assert_allclose(scores[base],[float(ref[f'fold{k}']) for k in range(1,6)],atol=1e-10,rtol=0)
    save('tune_single.csv',single,['model','setting'])
    save('tune_results.csv',scores,['hist','lightgbm'])
    def passes(pair, result):
        gain = np.array(result[base])-result[pair]
        return gain.mean() > 0 and sum(gain > 0) >= 4

    ranked = sorted(scores, key=lambda pair: np.mean(scores[pair]))
    eligible = [pair for pair in ranked if passes(pair, scores)]
    # Check the overall leader and the best candidate meeting the fold rule.
    shortlist = list(dict.fromkeys([base, ranked[0], *eligible[:1]]))
    check,_ = evaluate(X,y,shortlist,2025)
    save('tune_check.csv',check,['hist','lightgbm'])
    if eligible and passes(eligible[0], check):
        submit(X,y,eligible[0])


if __name__ == '__main__':
    main()

"""Evaluate paired v2 and v3_tree predictions without fitting new models."""
import csv
import numpy as np
from sklearn.model_selection import KFold
from train import ROOT, DATA, read

def main():
    data = read(DATA/'train.csv')
    y = data[:, -1]
    rows = []
    for seed, suffix in [(42,''),(137,'_137')]:
        with np.load(ROOT/f'residual_oof{suffix}.npz') as d:
            np.testing.assert_array_equal(data[:,0],d['id'])
            np.testing.assert_array_equal(y,d['target'])
            fold = d['fold']
            for k,(_,val) in enumerate(KFold(5,shuffle=True,random_state=seed).split(data),1):
                np.testing.assert_array_equal(np.flatnonzero(fold==k),val)
            a,b = d['predictions'][:,[list(d['names']).index(n) for n in ('v2','v3_tree')]].T
        if not np.isfinite([a,b]).all():
            raise ValueError('Incomplete OOF')
        delta = b-a
        optimum = np.clip(delta@(y-a)/(delta@delta),0,1)
        print(seed,'continuous optimum',optimum)
        for i in range(11):
            w = i/10
            sq = ((1-w)*a+w*b-y)**2
            scores = [np.sqrt(sq[fold==k].mean()) for k in range(1,6)]
            rows.append([seed,1-w,w,*scores,np.sqrt(sq.mean())])
    with (ROOT/'blend_residual_results.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['seed','v2_weight','residual_weight',*[f'fold{k}' for k in range(1,6)],'oof_rmse'])
        writer.writerows(rows)
    for left,right in zip(rows[:11],rows[11:]):
        print(left[2],left[-1],right[-1])

if __name__=='__main__':
    main()

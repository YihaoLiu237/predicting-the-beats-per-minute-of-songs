"""Nested OOF residual correction for two fixed blends."""
import csv
from compare_cv import fit_pair
from train import ROOT, DATA, read, SEED
import numpy as np
from sklearn.model_selection import KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def main(seed=42):
    suffix = "" if seed==42 else "_137"
    data = read(DATA/'train.csv')
    X,y = data[:,1:-1],data[:,-1]
    with np.load(ROOT/('compare_oof.npz' if seed==42 else 'repeat_oof.npz')) as d:
        np.testing.assert_array_equal(d['id'],data[:,0])
        np.testing.assert_array_equal(d['target'],y)
        np.testing.assert_array_equal(d['names'],['v2','v3','blend'])
        if seed == 42:
            fold,base = d['fold'],d['predictions'][:,:2]
        else:
            i, = np.flatnonzero(d['seeds']==seed)
            fold,base = d['fold'][i],d['predictions'][i,:,:2]
    labels = ['v2','v3','v2_ridge','v3_ridge','v2_tree','v3_tree']
    out = np.full((len(y),len(labels)),np.nan)
    out[:,:2] = base
    for k,(tr,val) in enumerate(KFold(5,shuffle=True,random_state=seed).split(X),1):
        np.testing.assert_array_equal(val,np.flatnonzero(fold==k))
        inner = np.full((len(tr),2),np.nan)
        for a,b in KFold(3,shuffle=True,random_state=SEED).split(tr):
            inner[b] = fit_pair(X[tr[a]],y[tr[a]],X[tr[b]])
        if not np.isfinite(inner).all():
            raise ValueError('Missing inner OOF')
        for j in range(2):
            xt = np.column_stack([X[tr],inner[:,j]])
            xv = np.column_stack([X[val],base[val,j]])
            residual = y[tr]-inner[:,j]
            models = [make_pipeline(StandardScaler(),Ridge(alpha=10000)),
                      HistGradientBoostingRegressor(max_iter=30,learning_rate=.03,
                        max_leaf_nodes=5,min_samples_leaf=500,l2_regularization=50,
                        early_stopping=False,random_state=SEED)]
            for m,model in enumerate(models,1):
                out[val,2*m+j] = base[val,j]+model.fit(xt,residual).predict(xv)
        print('outer fold',k,flush=True)
    if not np.isfinite(out).all():
        raise ValueError('Missing outer predictions')
    sq = (out-y[:,None])**2
    scores = np.array([np.sqrt(sq[fold==i].mean(axis=0)) for i in range(1,6)])
    pooled = np.sqrt(sq.mean(axis=0))
    with (ROOT/f'residual_results{suffix}.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['model',*range(1,6),'overall_oof','gain_vs_parent','wins'])
        for i,label in enumerate(labels):
            w.writerow([label,*scores[:,i],pooled[i],pooled[i%2]-pooled[i],
                        sum(scores[:,i]<scores[:,i%2])])
    np.savez(ROOT/f'residual_oof{suffix}.npz',id=data[:,0],fold=fold,target=y,names=labels,predictions=out)


if __name__=='__main__':
    import sys
    main(int(sys.argv[1]) if len(sys.argv)>1 else 42)

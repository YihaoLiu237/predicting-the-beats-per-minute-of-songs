"""Fold-local MLP and fixed-weight comparisons against stored tree OOF."""
import os
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
import csv
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from train import ROOT,DATA,read,SEED

WEIGHTS = (.05,.10,.20)
LABELS = ['v2','v3','mlp']+[f'{v}_mlp{int(100*w)}' for v in ['v2','v3'] for w in WEIGHTS]


def fit(x,y,z):
    ordered = [np.sort(c) for c in x.T]
    def transform(a):
        counts = [np.searchsorted(s,c,'right')-np.searchsorted(s,c,'left')
                  for s,c in zip(ordered,a.T)]
        return np.column_stack([a,np.log1p(np.column_stack(counts))])
    scaler = StandardScaler()
    xt = scaler.fit_transform(transform(x))
    xv = scaler.transform(transform(z))
    model = MLPRegressor(hidden_layer_sizes=(16,),activation='tanh',batch_size=2048,
                         learning_rate_init=.003,early_stopping=True,validation_fraction=.12,
                         max_iter=40,n_iter_no_change=4,tol=.00001,random_state=SEED)
    model.fit(xt,(y-y.mean())/y.std())
    return model.predict(xv)*y.std()+y.mean(),model.n_iter_


def run(data,d,seed,index=None):
    y = data[:,-1]
    X = data[:,1:-1]
    np.testing.assert_array_equal(d['id'],data[:,0])
    np.testing.assert_array_equal(d['target'],y)
    np.testing.assert_array_equal(d['names'],['v2','v3','blend'])
    fold,trees = d['fold'],d['predictions']
    if index is not None:
        fold,trees = fold[index],trees[index]
    pred = np.full(len(y),np.nan)
    iterations = []
    for k,(tr,val) in enumerate(KFold(5,shuffle=True,random_state=seed).split(X),1):
        np.testing.assert_array_equal(val,np.flatnonzero(fold==k))
        pred[val],epochs = fit(X[tr],y[tr],X[val])
        iterations.append(epochs)
        print(seed,k,epochs,flush=True)
    blends = [(1-w)*base+w*pred for base in trees[:,:2].T for w in WEIGHTS]
    all_p = np.column_stack([trees[:,:2],pred,*blends])
    if not np.isfinite(all_p).all():
        raise ValueError('Incomplete predictions')
    err = (all_p-y[:,None])**2
    rows = []
    for k in range(1,7):
        m = fold==k if k<=5 else fold>0
        corr = np.corrcoef(all_p[m,:3].T)[2,:2]
        rows.append([seed,k if k<=5 else 'OOF',iterations[k-1] if k<=5 else '',
                     *corr,*np.sqrt(err[m].mean(axis=0))])
    print(np.array(rows[-1][3:]),flush=True)
    return rows,pred


def main():
    data = read(DATA/'train.csv')
    rows,p = run(data,np.load(ROOT/'compare_oof.npz'),42)
    scores = rows[-1][5:]
    outputs = {'seed42':p}
    if min(scores[3:]) < min(scores[:2]):
        d = np.load(ROOT/'repeat_oof.npz')
        for i,s in enumerate(d['seeds']):
            extra,outputs[f'seed{s}'] = run(data,d,int(s),i)
            rows.extend(extra)
    with (ROOT/'mlp_results.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed','fold','epochs','corr_v2','corr_v3',*LABELS])
        writer.writerows(rows)
    np.savez(ROOT/'mlp_oof.npz',id=data[:,0],target=data[:,-1],**outputs)


if __name__=='__main__':
    main()

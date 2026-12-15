"""Paired song bootstrap. Public-sized simulations and full-size percentile CIs."""
import csv
import numpy as np
from sklearn.model_selection import KFold
from train import ROOT, DATA, read

SEEDS = (42,137)
PUBLIC = np.array([26.3853047973,26.3856591915,26.3858536632])
PAIRS = [(1,0),(2,0),(2,1)]
NAMES = ['v2','v3','Residual']
B = 1000


def load(seed, data):
    suffix = '' if seed == 42 else '_137'
    with np.load(ROOT/f'residual_oof{suffix}.npz') as d:
        np.testing.assert_array_equal(data[:,0],d['id'])
        np.testing.assert_array_equal(data[:,-1],d['target'])
        for k,(_,v) in enumerate(KFold(5,shuffle=True,random_state=seed).split(data),1):
            np.testing.assert_array_equal(v,np.flatnonzero(d['fold']==k))
        cols = [list(d['names']).index(n) for n in ['v2','v3','v3_tree']]
        p = d['predictions'][:,cols]
    if not np.isfinite(p).all():
        raise ValueError('Invalid OOF')
    return (p-data[:, -1,None])**2


def main():
    data = read(DATA/'train.csv')
    n = len(data)
    m = round(len(read(DATA/'test.csv'))*.2)
    errors = np.column_stack([load(s,data) for s in SEEDS])
    rng = np.random.default_rng(20261215)
    # Reuse the same row indices across models and split seeds.
    draws = np.empty((2,B,6))
    for b in range(B):
        ix = rng.integers(n,size=n)
        draws[0,b] = np.sqrt(errors[ix[:m]].mean(axis=0))
        draws[1,b] = np.sqrt((np.bincount(ix,minlength=n) @ errors)/n)
    np.savez(ROOT/'bootstrap_draws.npz',rmse=draws.reshape(2,B,2,3),sizes=[m,n],
             seeds=SEEDS,names=NAMES,public=PUBLIC)
    with (ROOT/'bootstrap_results.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','difference','oof','public','sim_low','sim_high','ci_low','ci_high','at_least_public'])
        for k,s in enumerate(SEEDS):
            sl = slice(3*k,3*k+3)
            sim,full = draws[:,:,sl]
            base = np.sqrt(errors[:,sl].mean(axis=0))
            reverse = (sim[:,0]<sim[:,1]) & (sim[:,1]<sim[:,2])
            print(s,base,'wins',np.bincount(sim.argmin(axis=1),minlength=3),'reverse',reverse.sum())
            for i,j in PAIRS:
                delta = sim[:,i]-sim[:,j]
                actual = PUBLIC[i]-PUBLIC[j]
                w.writerow([s,NAMES[i]+' - '+NAMES[j],base[i]-base[j],actual,
                            *np.quantile(delta,[.025,.975]),
                            *np.quantile(full[:,i]-full[:,j],[.025,.975]),sum(delta>=actual)/B])


if __name__=='__main__':
    main()

"""Cross-fit a single-feature gating rule inside each held-out fold."""
import csv
import numpy as np
from train import ROOT, DATA, header, read


def rmse(err):
    return np.sqrt(np.mean(err**2, axis=0))


def main():
    path = DATA/'train.csv'
    data = read(path)
    names = header(path)[1:-1]
    X, y = data[:,1:-1],data[:,-1]
    d = np.load(ROOT/'repeat_oof.npz')
    np.testing.assert_array_equal(d['id'], data[:,0])
    np.testing.assert_array_equal(d['target'], y)
    np.testing.assert_array_equal(d['names'], ['v2','v3','blend'])
    p = d['predictions']
    seeds = d['seeds']
    rows = []
    for j,name in enumerate(names):
        # Descriptive summaries only. Never use these cuts to choose weights.
        x = X[:,j]
        cuts = np.unique(np.quantile(x,[.25,.5,.75]))
        cuts = cuts[cuts>x.min()]
        idx = np.searchsorted(cuts,x,side='right')
        for b in range(len(cuts)+1):
            mask = idx==b
            e = p[:,mask,:2]-y[mask][None,:,None]
            a,c = np.sqrt(np.mean(e**2,axis=(0,1)))
            r = np.sqrt(np.mean(e**2,axis=1))
            rows.append([name,b+1,x[mask].min(),x[mask].max(),mask.sum(),a,c,a-c,*list(r[:,0]-r[:,1])])
    with (ROOT/'group_errors.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['feature','bin','min','max','songs','v2','v3','v2_minus_v3',*seeds])
        w.writerows(rows)
    out = np.full((*p.shape[:2],2),np.nan)
    choices=[]
    for i,seed in enumerate(seeds):
        for k in range(1,6):
            idx = np.flatnonzero(d['fold'][i]==k)
            halves = np.array_split(np.random.default_rng(int(seed)*10+k).permutation(idx),2)
            for side,(a,b) in enumerate([halves,halves[::-1]]):
                # Weight on v2 minimizing SSE, constrained to [0,1].
                delta = p[i,:,0]-p[i,:,1]
                residual = y-p[i,:,1]
                q = delta[a]**2
                z = delta[a]*residual[a]
                global_w = np.clip(z.sum()/q.sum(),0,1)
                out[i,b,0] = p[i,b,1]+global_w*delta[b]
                best = np.inf
                for j,name in enumerate(names):
                    cuts = np.unique(np.quantile(X[a,j],[.25,.5,.75]))
                    group = np.searchsorted(cuts,X[a,j],side='right')
                    den = np.bincount(group,weights=q,minlength=len(cuts)+1)
                    num = np.bincount(group,weights=z,minlength=len(cuts)+1)
                    weights = np.clip(np.divide(num,den,out=np.full_like(num,global_w),where=den>0),0,1)
                    loss = np.sum(den*weights**2-2*num*weights)
                    if loss < best:
                        best = loss
                        choice = name
                        local = weights[np.searchsorted(cuts,X[b,j],side='right')]
                choices.append(choice)
                out[i,b,1] = p[i,b,1]+local*delta[b]
    if not np.isfinite(out).all():
        raise ValueError('Incomplete predictions')
    err = np.concatenate([p,out],axis=2)-y[None,:,None]
    with (ROOT/'group_results.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','fold','v2','v3','half','global_fit','group_fit'])
        for i,seed in enumerate(seeds):
            for k in range(1,6):
                w.writerow([seed,k,*rmse(err[i,d['fold'][i]==k])])
            w.writerow([seed,'OOF',*rmse(err[i])])
        w.writerow(['all','OOF',*rmse(err.reshape(-1,5))])
    print({n:choices.count(n) for n in names})
    for row in sorted(rows,key=lambda r:r[7])[:2]+sorted(rows,key=lambda r:r[7])[-2:]:
        print(*row)

if __name__=='__main__':
    main()

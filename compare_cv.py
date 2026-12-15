from tune_cv import H, C, L, XGB, predict, blend
from train import ROOT, DATA, header, read, SEED
from sklearn.model_selection import KFold
import numpy as np

def fit_pair(x, y, z):
    # Only training values determine frequency tables.
    ordered = [np.sort(col) for col in x.T]
    def transform(a):
        freq = [(np.searchsorted(s,v,'right')-np.searchsorted(s,v,'left'))/len(x)
                for s,v in zip(ordered,a.T)]
        return np.column_stack([a,*freq])
    keys = [(n,'v2') for n in (H,C,L,XGB)] + [(L,'regularized')]
    p = predict(keys,transform(x),y,transform(z))
    return np.column_stack([blend(p,('v2',key)) for key in ('v2','regularized')])

def main():
    train,test,sample = [DATA/n for n in ('train.csv','test.csv','sample_submission.csv')]
    data,unseen,template = map(read,(train,test,sample))
    X,y = data[:,1:-1],data[:,-1]
    ids = template[:,0]
    if SEED != 42 or header(sample)!=['id','BeatsPerMinute'] or header(train)!=header(test)+['BeatsPerMinute'] or len(np.unique(ids))!=len(ids):
        raise ValueError('Schema or seed mismatch')
    np.testing.assert_array_equal(ids,unseen[:,0])
    def validate(path,expected):
        a = read(path)
        if header(path)!=header(sample) or a.shape!=template.shape or not np.isfinite(a).all():
            raise ValueError(path)
        np.testing.assert_array_equal(a[:,0],ids)
        np.testing.assert_allclose(a[:,1],expected,rtol=0,atol=1e-11)
        return a[:,1]
    full = fit_pair(X,y,unseen[:,1:])
    files = np.column_stack([validate(ROOT/f'submission_v{i+2}.csv',full[:,i]) for i in range(2)])
    print('Max differences',np.max(abs(full-files),axis=0),flush=True)
    fold = np.zeros(len(y),int)
    p = np.full((len(y),2),np.nan)
    for k,(tr,val) in enumerate(KFold(5,shuffle=True,random_state=42).split(X),1):
        if fold[val].any():
            raise ValueError('Repeated rows')
        fold[val] = k
        p[val] = fit_pair(X[tr],y[tr],X[val])
        print(k,flush=True)
    if not fold.all() or not np.isfinite(p).all():
        raise ValueError('Missing predictions')
    preds = np.column_stack([p,p.mean(axis=1)])
    np.savez(ROOT/'compare_oof.npz',id=data[:,0],fold=fold,target=y,predictions=preds,names=['v2','v3','blend'])
    errors = (preds-y[:,None])**2
    for k in range(1,6):
        print(k,sum(fold==k),np.sqrt(errors[fold==k].mean(axis=0)))
    score = np.sqrt(errors.mean(axis=0))
    print('OOF',score)
    if score[2] < min(score[:2]):
        path = ROOT/'submission_blend.csv'
        expected = files.mean(axis=1)
        if not path.exists():
            with path.open('x') as f:
                np.savetxt(f,np.column_stack([ids,expected]),fmt=['%d','%.17g'],delimiter=',',header=','.join(header(sample)),comments='')
        np.testing.assert_array_equal(validate(path,expected),expected)
        print('Verified blend',len(ids))

if __name__ == '__main__':
    main()

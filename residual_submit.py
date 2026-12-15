"""Fit a residual correction on three-fold OOF and preserve existing submissions."""
import csv
from residual_cv import fit_pair, KFold, SEED, DATA, ROOT, read, np, HistGradientBoostingRegressor
from train import header

def main():
    for suffix in ('','_137'):
        with (ROOT/f'residual_results{suffix}.csv').open() as f:
            results = {r['model']:r for r in csv.DictReader(f)}
        row = results['v3_tree']
        if int(row['wins'])<4 or float(row['gain_vs_parent'])<=0:
            raise ValueError('Insufficient validation support')
    data = read(DATA/'train.csv')
    X,y = data[:,1:-1],data[:,-1]
    test = read(DATA/'test.csv')
    sample = DATA/'sample_submission.csv'
    v3 = ROOT/'submission_v3.csv'
    template = read(sample)
    base = read(v3)
    ids = template[:,0]
    if header(sample)!=['id','BeatsPerMinute'] or header(v3)!=header(sample) or len(np.unique(ids))!=len(ids):
        raise ValueError('Unexpected schema or duplicate ID')
    np.testing.assert_array_equal(ids,test[:,0])
    np.testing.assert_array_equal(ids,base[:,0])
    inner = np.full(len(y),np.nan)
    for a,b in KFold(3,shuffle=True,random_state=SEED).split(X):
        inner[b] = fit_pair(X[a],y[a],X[b])[:,1]
    tree = HistGradientBoostingRegressor(max_iter=30,learning_rate=.03,
        max_leaf_nodes=5,min_samples_leaf=500,l2_regularization=50,
        early_stopping=False,random_state=SEED)
    tree.fit(np.column_stack([X,inner]),y-inner)
    pred = base[:,1]+tree.predict(np.column_stack([test[:,1:],base[:,1]]))
    result = np.column_stack([ids,pred])
    if not np.isfinite(result).all() or result.shape!=template.shape:
        raise ValueError('Invalid submission')
    out = ROOT/'submission_residual.csv'
    if not out.exists():
        with out.open('x') as f:
            np.savetxt(f,result,fmt=['%d','%.17g'],delimiter=',',header=','.join(header(sample)),comments='')
    np.testing.assert_array_equal(read(out),result)
    np.testing.assert_array_equal(header(out),header(sample))
    print('Verified',len(ids),out)

if __name__=='__main__':
    main()

"""Run with Python 3 and NumPy. Uses only the per-group totals distributed alongside this script."""
from pathlib import Path
import csv,json,numpy as np,hashlib
root=Path(__file__).resolve().parent
doc=json.loads((root/'rank.json').read_text())
for key in ('hugsim','world'):
    info=doc[key];data=root/(info['name']+'_groups.csv')
    assert hashlib.sha256(data.read_bytes()).hexdigest()==info['group_sums']
    with data.open(encoding='utf-8-sig',newline='')as f:
        header,*rows=csv.reader(f)
    names=header[2:];n=len(rows);b=doc['replicates']
    X=np.array([r[1:]for r in rows],dtype=float)
    sizes=X[:,0];sums=X[:,1:]
    assert int(sizes.sum())==info['n']and n==info['groups']
    mean=sums.sum(0)/sizes.sum()
    choices=np.random.default_rng(doc['seed']).integers(0,n,(b,n))
    score=sums[choices].sum(1)/sizes[choices].sum(1)[:,None]
    leave=(sums.sum(0)-sums)/(sizes.sum()-sizes)[:,None]
    def top(v):
        best=v>=v.max(1,keepdims=True)-1.e-9
        return (best/best.sum(1,keepdims=True)).sum(0)
    share=top(score)/b;jack=top(leave);winner=int(mean.argmax())
    assert names[winner]==info['rank'][0]
    for j,a in enumerate(names):
        r=info['table'][a]
        ci=np.quantile(score[:,winner]-score[:,j],[.025,.975])
        np.testing.assert_allclose([mean[j],share[j],jack[j],*ci],[r['score'],r['top_share'],r['jack_top'],*r['ci']],rtol=0,atol=1.e-7)
    print(key,names[winner],round(mean[winner],4),round(share[winner],4),int(jack[winner]),n)

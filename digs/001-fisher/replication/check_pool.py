"""Evaluate the compact listing on a completed Chinese fit. No label file is read."""
from pathlib import Path
import numpy as np, sys, csv
from temporal_pool import contributions,pool
from front import reduced
def verify(m,result):
    data=np.load(m/'prepared/zh-CN/test/cep.npy',allow_pickle=False)
    ids=np.load(m/'prepared/zh-CN/test/ids.npy',allow_pickle=False)
    x=reduced(data,10,.5).astype('d')
    p=np.pad(x,((0,0),(1,1),(0,0)),mode='edge')
    raw=np.concatenate([x,(p[:,2:]-p[:,:-2])*.5],axis=2)
    params=np.load(m/'cache/zh-CN/fisher.npz',allow_pickle=False)
    feats=(raw-params['center'])/params['scale']
    with (result/'pred/zh-CN.csv').open(newline='',encoding='utf8') as handle:
        reference=list(csv.DictReader(handle))
    assert len(feats)==len(reference)==530
    assert list(ids)==[a['id'] for a in reference]
    pairs=[]
    for f in feats:
        h=contributions(f,params['mix'],params['mu'],params['var'])
        pairs.append(pool(h))
    for j,(key,weight) in enumerate([('fisher_global','global_w'),('fisher_time','time_w')]):
        out=(np.stack([pair[j] for pair in pairs]) @ params[weight]).argmax(axis=1)
        n=int(np.sum(out==[int(a[key]) for a in reference]))
        print(key,'agreement with batched implementation',n,'/',len(out))
        assert n==len(out)

if __name__=='__main__':
    r=Path(sys.argv[1])
    verify(r/'mlcommons',r/'many_results')

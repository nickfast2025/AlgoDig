"""Controlled test of what the time mean of a short utterance contributes."""
from pathlib import Path
import sys,csv,hashlib,json,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'blind'))
from data import training, test_array, SEEDS, digest
from front import reduced

def fit_shrink(cep,y):
    means=cep[:,:,1:10].astype('d').mean(1)
    center=means.mean(0)
    z=means-center
    T=z.T@z/len(z)
    B=np.zeros((9,9))
    for word in np.unique(y):
        a=z[y==word]
        B+=len(a)*np.outer(a.mean(0),a.mean(0))/len(z)
    H=np.linalg.solve(T+.05*np.trace(T)/9*np.eye(9),B).T
    return center,H

def project(cep,center,H):
    # reduced(...,0) still fully centers the energy coordinate, smooths, weights and RMS normalizes.
    x=cep[:,:,:10].copy()
    m=x[:,:,1:].astype('d').mean(1)
    x[:,:,1:]+=(((m-center)@H.T)-m)[:,None,:].astype('f')
    return reduced(x,10,0.)

def array_for(name,cep,params):
    center,H=params
    if name in ('gru','lstm','svm','whole_svm','label_shuffle'):return reduced(cep,10,.5)
    if name in ('gru_cmn','cmn_svm'):return reduced(cep,10,1.)
    if name=='raw_svm':return reduced(cep,10,0.)
    if name=='center_svm':return project(cep,center,np.eye(9)*.5)
    if name in ('linear_svm','linear_gru'):return project(cep,center,H)
    raise ValueError(name)
def load_task(base,tag,test=True):
    folder=base/tag
    if tag in ('arabic','mini'):
        with np.load(folder/'train.npz') as f:
            y=f['y'];train={k:f[k] for k in f.files if k not in ('ids','y')};used=set(f['ids'])
        if not test:return train,y
        with np.load(folder/'test.npz') as f:
            assert 'y' not in f.files
            ids=f['ids'];xt={k:f[k] for k in f.files if k!='ids'}
    else:
        assert tag in ('main','transfer')
        blind=base/'blind'
        train,y,group,used=training(blind/'input',blind/'train',tag,('cep',))
        if not test:return train,y
        batch=[test_array(blind/'input',i,('cep',)) for i in range(25,61)]
        ids=np.concatenate([k for k,j in batch]);xt={'cep':np.concatenate([j['cep'] for k,j in batch])}
    assert len(y)==len(used) and len(ids)==len(set(ids)) and not set(ids)&used
    return train,y,xt,ids
def export(folder,ids,d,part):
    dest=folder/('guess_'+part+'.csv')
    with dest.with_suffix('.tmp').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id',*d.keys()]);w.writerows(zip(ids,*d.values()))
    dest.with_suffix('.tmp').replace(dest)
    print('Output',dest,len(ids),digest(dest),flush=True)

"""Diagnostic extensions run only after the word benchmark. No published model is changed."""
from pathlib import Path
import sys,csv,json,time,os,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'fisher'))
from recipe import patches,learn,encode,gram,solve,reduced,D,load_task,digest
from data import training,test_array,SEEDS
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def output(folder,tag,ids,preds):
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(tag+'.csv')
    assert len(ids)==len(set(ids)) and all(len(x)==len(ids) for x in preds.values())
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id',*list(preds)]);w.writerows(zip(ids,*preds.values()))
    print('Saved',tag,len(ids),digest(path),flush=True)
def truth(tag,dest):
    p=dest.parent/'extra_results'/('pred_'+tag+'.csv')
    if tag=='small':p=dest.parent/'locked_results'/'pred_small_25_60.csv'
    return {r['id']:int(r['y' if tag!='small' else 'digit']) for r in read(p)}
def rates(folder,tag,labels):
    data=read(folder/(tag+'.csv'))
    assert len(labels)==len(data) and set(labels)=={r['id'] for r in data}
    rates={k:sum(int(r[k])==labels[r['id']] for r in data)/len(data) for k in list(data[0])[1:]}
    print(tag,{k:round(v*100,4) for k,v in rates.items()},flush=True)
    return rates
def heldout(base,tag):
    n,_={'main':(24,25),'small':(6,25),'transfer':(0,25)}[tag]
    train,y,group,used=training(base/'blind'/'input',base/'blind'/'train',tag,('cep','mel'))
    batches=[test_array(base/'blind'/'input',k,('cep','mel')) for k in range(25,61)]
    test={k:np.concatenate([j[k] for _,j in batches]) for k in ('cep','mel')}
    ids=np.concatenate([v for v,_ in batches])
    assert not set(ids)&used
    return train,y,test,ids
def task(base,tag):
    if tag in ('arabic','mini'):return load_task(base,tag)
    return heldout(base,tag)
def fisher_fit(cep,y):
    fit=learn(cep);X=encode(cep,fit)
    G=gram(X);Y=np.eye(len(np.unique(y)))[y]-1/len(np.unique(y));rhs=X.T@Y
    wg=solve(G[:D,:D]/.6,rhs[:D]/np.sqrt(.6))
    wt=solve(G,rhs)
    return fit,wg,wt,X,G
def fisher_predict(cep,fit,wg,wt):
    Z=encode(cep,fit)
    return ((Z[:,:D]/np.sqrt(.6))@wg).argmax(1),(Z@wt).argmax(1)

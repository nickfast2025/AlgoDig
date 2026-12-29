"""CPU models using only official training labels. Input names and speakers are not model features."""
from read_base import *
import os,time,math,gc
import numpy as np
from threadpoolctl import threadpool_limits
from registry import validate_registry,check_inputs,model_files,write_csv,SEEDS,ALGORITHMS
sys.path.insert(0,str(ROOT/'commands35'))
from compare_full import inputs,normalized_patches,neural_predict,learn_dictionary,encode,patches,solve,fisher_predict,D
def classic(base,dest,classes):
    X=inputs(base,'train','cep');y=inputs(base,'train','y')
    T=inputs(base,'test','cep')
    assert set(y)==set(range(classes))
    start=time.time()
    fit=learn_dictionary(X)
    print(utc(),'Dictionary',fit[2].n_iter_,fit[2].converged_,round(time.time()-start,1),flush=True)
    G=np.zeros((4*D,4*D),'d');R=np.zeros((4*D,classes),'d')
    for j in range(0,len(X),2000):
        z=encode(patches(X[j:j+2000]),fit).astype('d')
        G+=z.T@z;R+=z.T@(np.eye(classes)[y[j:j+2000]]-1/classes)
        if j%10000==0:print('Accumulated',j,round(time.time()-start,1),flush=True)
    del z
    w1=solve(G[:D,:D]/.6,R[:D]/np.sqrt(.6));w2=solve(G,R)
    del G,R
    answers=[[],[]]
    for i in range(0,len(T),512):
        for a,z in zip(answers,fisher_predict(patches(T[i:i+512]),fit,w1,w2)):a.extend(z)
    path=dest/'fisher.npz';g=fit[2]
    np.savez(path,avg=fit[0],sd=fit[1],means=g.means_,var=g.covariances_,w=g.weights_,wg=w1,wt=w2)
    return dict(zip(['fisher_global','fisher_time'],answers)),dict(training_n=len(y),weights=sha(path),
                   converged=bool(g.converged_),iterations=int(g.n_iter_))
def fit_net(X,y,seed,tag,key,dest,classes,fingerprint):
    sys.path.insert(0,str(ROOT/'pooling'))
    from train import Regions,More,torch,nn,n,F
    torch.manual_seed(seed)
    if key=='delta':net=More(20,classes,48,1)
    elif key=='pool':
        net=Regions();net.head[-1]=nn.Linear(4*192,classes)
    else:
        assert key=='dscnn'
        net=n.KWConv();net.layers[-1]=nn.Linear(48,classes)
        net=net.to(memory_format=torch.channels_last)
    seq=key!='dscnn'
    path=dest/f'{key}_{seed}.pt';record=path.with_suffix('.json')
    ckpt=path.with_suffix('.ckpt')
    if path.exists() and record.exists():
        m=get(record)
        assert m['weights']==sha(path) and m['fingerprint']==fingerprint
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return net,m
    epochs=22 if seq else 30
    opt=torch.optim.AdamW(net.parameters(),lr=.004 if seq else .003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00035 if seq else .0001)
    history=[]
    if ckpt.exists():
        v=torch.load(ckpt,weights_only=True,map_location='cpu')
        assert v['fingerprint']==fingerprint
        net.load_state_dict(v['net']);opt.load_state_dict(v['optimizer']);sched.load_state_dict(v['sched'])
        torch.set_rng_state(v['rng']);history=v['history']
    B=torch.from_numpy(y).long()
    for epoch in range(len(history),epochs):
        t=time.time();losses=0.;net.train()
        for batch in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(net(X[batch]),B[batch],label_smoothing=.03)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            losses+=float(loss.detach())*len(batch)
        sched.step();history.append(losses/len(y));assert np.isfinite(history[-1])
        tmp=path.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),sched=sched.state_dict(),
                    rng=torch.get_rng_state(),history=history,fingerprint=fingerprint),tmp)
        tmp.replace(ckpt)
        print(utc(),tag,key,seed,epoch+1,round(history[-1],5),'seconds',round(time.time()-t,2),flush=True)
    torch.save(net.state_dict(),path)
    meta=dict(name=key,seed=seed,training_n=len(y),weights=sha(path),epochs=epochs,batch_size=128,
              history=history,parameters=sum(x.numel() for x in net.parameters()),fingerprint=fingerprint)
    put(record,meta)
    return net,meta
def train_neural(base,dest,tag,key,classes,fingerprint):
    from networks import torch
    torch.set_num_threads(2 if key=='dscnn' else 1)
    y=inputs(base,'train','y')
    assert set(y)==set(range(classes))
    if key!='dscnn':x,t,aux=normalized_patches(base)
    else:x,t,aux=inputs(base,'train','mel'),inputs(base,'test','mel'),{}
    X,T=map(torch.from_numpy,(x,t));pred={};meta={'normalization':aux,'runs':[]}
    for seed in SEEDS:
        net,info=fit_net(X,y,seed,tag,key,dest,classes,fingerprint)
        meta['runs'].append(info)
        pred[key+'_'+str(seed)]=neural_predict(net,T)
        del net;gc.collect()
    return pred,meta
def run(directory,cache,out,jobs):
    protocol=validate_registry(out)
    for job in jobs:
        tag,key=job.split(':')
        assert tag in tasks and key in ALGORITHMS
        base=directory/tag;dest=cache/tag
        dest.mkdir(parents=True,exist_ok=True)
        a=check_inputs(base,out,tag)
        f1,f2=model_files(out,tag,key)
        if f1.exists() and f2.exists():
            info=get(f2)
            assert info['scores']==sha(f1) and info['protocol']==protocol
            continue
        assert not (out/(tag+'_seal.json')).exists()
        ids=inputs(base,'test','ids')
        assert len(set(ids))==len(ids)==a['test']['n']
        assert not set(inputs(base,'train','ids'))&set(ids)
        C=len(a['labels'])
        print(utc(),'Starting',tag,key,C,flush=True)
        if key=='old':
            with threadpool_limits(1):pred,metadata=classic(base,dest,C)
        else:pred,metadata=train_neural(base,dest,tag,key,C,protocol)
        assert all(len(v)==len(ids) and min(v)>=0 and max(v)<C for v in pred.values())
        assert validate_registry(out)==protocol
        write_csv(f1,['id',*pred],zip(ids,*pred.values()))
        put(f2,dict(utc=utc(),task=tag,name=key,protocol=protocol,scores=sha(f1),metadata=metadata))
        print(utc(),tag,key,'Saved predictions',len(ids),flush=True)
        gc.collect()
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*map(Path,sys.argv[1:4]),sys.argv[4:])

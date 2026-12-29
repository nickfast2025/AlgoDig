"""Both transfer and full-vocabulary experiments. The models cannot read the test key."""
from pathlib import Path
import sys,json,time,csv,gc,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'checks'))
from common import training,patches,encode,gram,solve,D,reduced,fisher_fit,fisher_predict,read,digest,test_array
from old import make_svc,infer
sys.path.insert(0,str(ROOT/'grid'))
from segments import learn_dictionary
SEEDS=(17,29,43)
def load(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def inputs(base,kind,field):
    assert kind in ('train','test') and not(kind=='test' and field=='y')
    return np.load(base/kind/(field+'.npy'),mmap_mode='c',allow_pickle=False)
def save(out,arm,name,ids,preds,meta):
    stem=arm+'_'+name
    p=out/(stem+'.csv')
    assert len(ids)==len(set(ids))
    assert all(len(v)==len(ids) and min(v)>=0 and max(v)<(35 if arm=='full' else 10) for v in preds.values())
    with p.with_suffix('.tmp').open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['id',*preds]);wr.writerows(zip(ids,*preds.values()))
    p.with_suffix('.tmp').replace(p)
    dump(out/(stem+'.json'),dict(sha256=digest(p),n=len(ids),arm=arm,metadata=meta))
    print('Saved predictions',stem,len(ids),digest(p),flush=True)

def transfer_old(base,out,donor,reference):
    # Refit from the fixed digit training data, first check earlier predictions exactly.
    q=donor/'blind'
    tr,y,group,trainids=training(q/'input',q/'train','main',('cep',))
    ids=inputs(base,'test','ids');te=inputs(base,'test','cep')
    assert not set(ids)&trainids
    a=reduced(tr['cep'],10,.5)
    model=make_svc(a,y,True,base)[0]
    check=read(reference/'locked_results/pred_main_25_60.csv')
    compare=read(reference/'fisher_results/guesses_main.csv')
    cls={}
    cls['svm']=infer(model,reduced(te,10,.5),a,True)
    for i,s in enumerate(range(25,61)):
        keys,X=test_array(q/'input',s,('cep',))
        guess=infer(model,reduced(X['cep'],10,.5),a,True)
        part=check[i*500:(i+1)*500]
        assert list(keys)==[r['id'] for r in part] and guess.tolist()==[int(r['svm']) for r in part]
    del model;gc.collect()
    f,w1,w2,X,G=fisher_fit(patches(tr['cep']),y)
    del X,G
    for i,s in enumerate(range(25,61)):
        keys,X=test_array(q/'input',s,('cep',))
        guess=fisher_predict(patches(X['cep']),f,w1,w2)
        part=compare[i*500:(i+1)*500]
        assert list(keys)==[r['id'] for r in part]
        for k,pred in zip(['fisher_global','fisher_time'],guess):
            assert pred.tolist()==[int(r[k]) for r in part]
    cls['fisher_global'],cls['fisher_time']=fisher_predict(patches(te),f,w1,w2)
    save(out,'donor','old',ids,cls,dict(earlier_predictions_reproduced=18000,training_n=len(y),
                                        converged=bool(f[2].converged_),iterations=int(f[2].n_iter_)))

def neural_predict(net,X):
    import torch
    net.eval()
    with torch.no_grad():return torch.cat([net(q).argmax(1) for q in X.split(256)]).numpy()
def transfer_nets(base,out,donor,rich_cache,reference):
    import rich
    import networks as nn
    from networks import torch
    tr,y,group,used=training(donor/'blind'/'input',donor/'blind'/'train','main',('cep',))
    f=patches(tr['cep']);mu=f.mean((0,1));sd=f.std((0,1))+1.e-6
    del f,tr
    ids=inputs(base,'test','ids');cep=inputs(base,'test','cep');mel=inputs(base,'test','mel')
    assert not used&set(ids)
    prev=load(reference/'locked_results/seal_main_25_60.json')['models']
    diag=load(reference/'check_results/rich_main.json')
    results={};meta={}
    for name in ('gru','delta','mel2','dscnn'):
        if name=='gru':X=torch.from_numpy(reduced(cep,10,.5))
        elif name=='dscnn':X=torch.from_numpy(mel)
        elif name=='delta':X=torch.from_numpy(((patches(cep)-mu)/sd).astype('f'))
        else:X=torch.from_numpy(mel.transpose(0,2,1).copy())
        for seed in SEEDS:
            key=name+'_'+str(seed)
            if name in ('gru','dscnn'):
                file=donor/'blind/models/main'/f'{name}-{seed}.pt'
                check=prev[file.with_suffix('.json').name]['weights_sha256'];net=nn.build(name)
            else:
                file=rich_cache/'main'/f'{name}_{seed}.pt'
                check=next(m['weights'] for m in diag if (m['model'],m['seed'])==(name,seed))
                net=rich.More(20,10,48,1) if name=='delta' else rich.More(40,10,80,2)
            assert digest(file)==check
            net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
            results[key]=neural_predict(net,X);meta[key]=check
            print('Predicted with frozen AudioMNIST network',key,len(ids),flush=True)
        del X
    save(out,'donor','net',ids,results,meta)

def durations(tr,y,te):
    mu=tr.mean(0);sd=tr.std(0)+1.e-6
    a=(tr-mu)/sd;x=(te-mu)/sd
    scores=[]
    for k in range(35):
        values=a[y==k];v=x-values.mean(0)
        h=np.cov(values.T)+np.eye(2)*.05
        scores.append(np.log(len(values)/len(y))-.5*(np.linalg.slogdet(h)[1]+(v*np.linalg.solve(h,v.T).T).sum(1)))
    return np.stack(scores,axis=1).argmax(1)
def full_old(base,out):
    X=inputs(base,'train','cep');y=inputs(base,'train','y')
    T=inputs(base,'test','cep');ids=inputs(base,'test','ids')
    assert set(y)==set(range(35))
    res={'duration':durations(inputs(base,'train','lengths'),y,inputs(base,'test','lengths'))}
    t=time.time()
    f=learn_dictionary(X)
    print('Dictionary',f[2].n_iter_,f[2].converged_,round(time.time()-t,1),flush=True)
    A=np.zeros((4*D,4*D),'d');B=np.zeros((4*D,35),'d')
    for j in range(0,len(X),2000):
        z=encode(patches(X[j:j+2000]),f).astype('d')
        A+=z.T@z;B+=z.T@(np.eye(35)[y[j:j+2000]]-1/35.)
        if j%10000==0:print('Accumulated',j,round(time.time()-t,1),flush=True)
    del z
    wg=solve(A[:D,:D]/.6,B[:D]/np.sqrt(.6));wt=solve(A,B)
    del A,B
    result=[[],[]]
    for i in range(0,len(T),1000):
        for dst,arr in zip(result,fisher_predict(patches(T[i:i+1000]),f,wg,wt)):dst.extend(arr)
    res.update(fisher_global=result[0],fisher_time=result[1])
    g=f[2]
    path=base/'models'/'fv.npz'
    np.savez(path,avg=f[0],sd=f[1],means=g.means_,var=g.covariances_,w=g.weights_,wg=wg,wt=wt)
    save(out,'full','old',ids,res,dict(training_n=len(y),weights_sha256=digest(path),
                                    converged=bool(g.converged_),iterations=int(g.n_iter_)))
def normalized_patches(base):
    X=inputs(base,'train','cep');T=inputs(base,'test','cep')
    first=np.zeros(20);second=np.zeros(20)
    for i in range(0,len(X),1500):
        p=patches(X[i:i+1500]);first+=p.sum((0,1));second+=(p*p).sum((0,1))
    mu=first/(len(X)*28)
    sd=np.sqrt(np.maximum(0,second/(len(X)*28)-mu*mu))+1.e-6
    def apply(A):
        q=np.empty((len(A),28,20),'f')
        for i in range(0,len(A),1500):q[i:i+1500]=(patches(A[i:i+1500])-mu)/sd
        return q
    return apply(X),apply(T),dict(mu=mu.tolist(),sd=sd.tolist())
def train_net(base,name,X,y,seed):
    import networks as nn
    from networks import torch
    def new():
        if name=='delta':
            net=nn.Digits(20,48);net.head[-1]=nn.nn.Linear(4*48,35)
        else:
            net=nn.KWConv()
            net.layers[-1]=nn.nn.Linear(48,35)
            net=net.to(memory_format=torch.channels_last)
        return net
    torch.manual_seed(seed)
    net=new()
    path=base/'models'/f'{name}_{seed}.pt'
    info=path.with_suffix('.json')
    ckpt=path.with_suffix('.ckpt')
    if path.exists() and info.exists():
        meta=load(info);assert digest(path)==meta['weights_sha256']
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        return net,meta
    seq=name=='delta';epochs=22 if seq else 30
    opt=torch.optim.AdamW(net.parameters(),lr=.004 if seq else .003,weight_decay=.01)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00035 if seq else .0001)
    history=[]
    if ckpt.exists():
        snap=torch.load(ckpt,weights_only=True,map_location='cpu')
        net.load_state_dict(snap['net']);opt.load_state_dict(snap['optimizer']);sched.load_state_dict(snap['sched'])
        torch.set_rng_state(snap['rng']);history=snap['history']
    B=torch.from_numpy(y).long()
    for epoch in range(len(history),epochs):
        t=time.time();losses=0.;net.train()
        for batch in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            loss=nn.F.cross_entropy(net(X[batch]),B[batch],label_smoothing=.03)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
            losses+=float(loss.detach())*len(batch)
        sched.step();history.append(losses/len(y));assert np.isfinite(history[-1])
        temp=path.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),optimizer=opt.state_dict(),sched=sched.state_dict(),
                        rng=torch.get_rng_state(),history=history),temp)
        temp.replace(ckpt)
        print('Training',name,seed,epoch+1,round(history[-1],5),round(time.time()-t,2),flush=True)
    torch.save(net.state_dict(),path)
    meta=dict(name=name,seed=seed,training_n=len(y),weights_sha256=digest(path),epochs=epochs,batch_size=128,
              history=history,parameters=sum(x.numel() for x in net.parameters()))
    dump(info,meta)
    return net,meta
def full_net(base,out,name):
    import networks as nn
    from networks import torch
    ids=inputs(base,'test','ids');y=inputs(base,'train','y')
    if name=='delta':x,t,aux=normalized_patches(base)
    else:x,t,aux=inputs(base,'train','mel'),inputs(base,'test','mel'),{}
    X,T=map(torch.from_numpy,(x,t));results={};meta={'normalization':aux,'runs':[]}
    for seed in SEEDS:
        net,params=train_net(base,name,X,y,seed)
        meta['runs'].append(params)
        results[name+'_'+str(seed)]=neural_predict(net,T)
    save(out,'full',name,ids,results,meta)
def main():
    base=Path(sys.argv[1]);out=Path(sys.argv[2]);proc=sys.argv[3]
    assert (out/'protocol.json').is_file()
    (base/'models').mkdir(exist_ok=True)
    with threadpool_limits(1,user_api='blas'):
        if proc=='donor_old':
            with threadpool_limits(1):transfer_old(base,out,*map(Path,sys.argv[4:6]))
        elif proc=='donor_net':transfer_nets(base,out,*map(Path,sys.argv[4:7]))
        elif proc=='full_old':
            with threadpool_limits(1):full_old(base,out)
        elif proc in ('delta','dscnn'):full_net(base,out,proc)
        else:raise ValueError(proc)
if __name__=='__main__':main()

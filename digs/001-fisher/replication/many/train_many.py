"""Train four Fisher encoders and both fixed 3-seed BiGRUs on separate ten-word tasks.
The model code only loads training labels and arrays named in the input manifest.
"""
from pathlib import Path
import sys,csv,json,time,gc,datetime
import numpy as np
from threadpoolctl import threadpool_limits
from inventory import get,put,sha,LANGS
S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/'pooling'))
from train import Regions,n,More,torch,predict,patches,SEEDS,output
from fisher_diagnostic import local,learn,matrices,gram,solve
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def lock(out):
    prep=get(out/'preprocessing.json')
    for f,h in prep['sources'].items():assert sha(S/f)==h
    src=['many/train_many.py','verify_many.py','pooling/train.py','checks/common.py','checks/rich.py',
         'checks/fisher_diagnostic.py','fisher/recipe.py','extension/transform.py','blind/networks.py',
         'blind/data.py','gru.py']
    cfg=dict(sources={k:sha(S/k) for k in src},preprocessing=sha(out/'preprocessing.json'),
             languages=LANGS,seeds=list(SEEDS),threads=torch.get_num_threads())
    assert cfg['seeds']==[17,29,43]
    target=out/'protocol.json'
    if target.exists():
        old=get(target);old.pop('utc')
        assert old==cfg
    else:
        assert not (out/'pred').exists()
        put(target,dict(utc=utc(),**cfg))
        print('Training locked',sha(target),flush=True)
    return sha(target)
def fisher(train,y,test,cache,tag):
    pred={};hashes={}
    with threadpool_limits(1):
        for mode,name in [('static','static'),('base','fisher')]:
            begin=time.time()
            X=local(train,mode)
            fit=learn(X);M=matrices(X,fit);w=M.shape[1]//4
            assert w==(504 if mode=='static' else 984)
            cov=gram(M);rhs=M.T@(np.eye(10)[y]-.1)
            wg=solve(cov[:w,:w]/.6,rhs[:w]/np.sqrt(.6))
            wt=solve(cov,rhs)
            del cov,rhs,M,X
            model=fit[2]
            path=cache/(name+'.npz')
            np.savez(path,center=fit[0],scale=fit[1],mix=model.weights_,mu=model.means_,var=model.covariances_,
                global_w=wg,time_w=wt)
            hashes[name]=dict(weights=sha(path),converged=bool(model.converged_),n_iter=int(model.n_iter_))
            glob=[];part=[]
            for i in range(0,len(test),500):
                z=matrices(local(test[i:i+500],mode),fit)
                glob.extend(((z[:,:w]/np.sqrt(.6))@wg).argmax(1))
                part.extend((z@wt).argmax(1))
            pred[name+'_global']=glob;pred[name+'_time']=part
            del fit,wg,wt,z;gc.collect()
            print(utc(),tag,name,'models complete',round(time.time()-begin,1),flush=True)
    return pred,hashes
def models(train,y,test,cache,tag,fingerprint):
    A=patches(train);B=patches(test)
    mu=A.mean(axis=(0,1));sd=A.std(axis=(0,1))+1.e-6
    X=torch.from_numpy(((A-mu)/sd).astype('f'));Q=torch.from_numpy(((B-mu)/sd).astype('f'))
    pred={};metadata={}
    for name in ('delta','pool'):
        params=22474 if name=='delta' else 29386
        n.build=(lambda _:More(20,10,48,1)) if name=='delta' else (lambda _:Regions())
        for seed in SEEDS:
            t=time.time()
            label=name+'_'+str(seed);path=cache/(label+'.pt');log=path.with_suffix('.json')
            if not (path.exists() and log.exists()):
                meta=n.train('gru',X,y,seed,path)
                meta.update(weights=sha(path),model=name,task=tag,training_n=len(y),inputs=fingerprint)
                put(log,meta)
            meta=get(log)
            assert meta['seed']==seed and meta['epochs']==22 and meta['parameters']==params and meta['model']==name
            assert meta['inputs']==fingerprint and meta['training_n']==len(y) and meta['task']==tag and sha(path)==meta['weights']
            network=n.build('gru')
            network.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            pred[label]=predict(network,Q)
            metadata[label]=meta
            print(utc(),tag,label,'completed, seconds',round(time.time()-t,1),flush=True)
    return pred,metadata
def run(root,cache,out,tasks):
    ph=lock(out)
    assert not (out/'seal.json').exists()
    for tag in tasks:
        assert tag in LANGS
        inventory=out/'inventory'/(tag+'.json');info=get(inventory)
        if not info['eligible']:continue
        src=root/tag;dest=cache/tag;folder=out/'pred'
        dest.mkdir(exist_ok=True,parents=True)
        fingerprint=dict(protocol=ph,inventory=sha(inventory))
        assert set(info['arrays'])=={'train/ids.npy','train/cep.npy','train/labels.npy','test/ids.npy','test/cep.npy'}
        for f,h in info['arrays'].items():assert sha(src/f)==h
        path=folder/(tag+'.csv');desc=folder/(tag+'.json')
        if path.exists() and desc.exists():
            assert get(desc)['predictions']==sha(path) and get(desc)['inputs']==fingerprint
            continue
        def load(k):return np.load(src/(k+'.npy'),allow_pickle=False)
        y=load('train/labels');train=load('train/cep');test=load('test/cep')
        tr=load('train/ids');ids=load('test/ids')
        assert len(tr)==len(train)==len(y)==info['final']['train_n'] and len(ids)==len(test)==info['final']['test_n']
        assert train.shape[1:]==test.shape[1:]==(28,10) and set(y)==set(range(10))
        assert len(set(tr)|set(ids))==len(y)+len(ids) and list(ids)==sorted(ids) and list(tr)==sorted(tr)
        print(utc(),tag,'train',len(y),'predict',len(ids),flush=True)
        answers,classic=fisher(train,y,test,dest,tag)
        nets,neural=models(train,y,test,dest,tag,fingerprint)
        answers.update(nets)
        assert len(answers)==10 and all(set(p)<=set(range(10)) for p in answers.values())
        assert lock(out)==ph
        output(folder,tag,ids,answers)
        put(desc,dict(utc=utc(),inputs=fingerprint,classic=classic,neural=neural,predictions=sha(path)))
        del train,test,answers,nets;gc.collect()
    print(utc(),'Requested fits completed',list(tasks),flush=True)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*map(Path,sys.argv[1:4]),sys.argv[4:] or LANGS)

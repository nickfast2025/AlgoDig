"""Direct test of the isolated-word classifier on automatically inferred word boundaries.

The reference spans here come exclusively from TRAINING. For test utterances both
recognizers have to keep exactly the word intervals proposed by the GMM decoder.
"""
from gmm_grid import *
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'fisher'))
import recipe as fv
import warnings
from sklearn.mixture import GaussianMixture
from sklearn.exceptions import ConvergenceWarning

def training_spans(state):
    # Six words use disjoint sub-vocabularies. Ignore short pauses.
    ids=state//S
    cuts=np.r_[0,1+np.nonzero(ids[1:]!=ids[:-1])[0],len(ids)]
    return [(int(ids[a]),int(a),int(b)) for a,b in zip(cuts,cuts[1:]) if ids[a]<C]

def stretch(x):
    assert len(x)>=S
    v=x[:,:10].copy();v[:,0]*=3.
    v=gaussian_filter1d(v,max(.55,len(v)/28*.42),axis=0)
    t=np.linspace(0,len(v)-1,28)
    i=np.floor(t).astype(int)
    return (v[i]+(v[np.minimum(i+1,len(v)-1)]-v[i])*(t-i)[:,None]).astype('f')

def cut(raw_data,spans):
    assert len(raw_data['lens'])==len(spans)
    lengths=[];q=[];off=0
    for n,parts in zip(raw_data['lens'],spans):
        edge=0
        for word,a,b in parts:
            assert edge<=a<b<=n and a+S<=b
            lengths.append(b-a)
            q.append(stretch(raw_data['x'][off+a:off+b]))
            edge=b
        off+=int(n)
    assert off==len(raw_data['x'])
    return np.stack(q),np.array(lengths,dtype='i4')

def directory(base):
    d=base/'segments';d.mkdir(exist_ok=True)
    return d

def prep(base):
    d=directory(base)
    X=np.lib.format.open_memmap(d/'x.npy',dtype='f',mode='w+',shape=(len(G['train'])*6000,28,10))
    ys=[];lens=[]
    for i,s in enumerate(G['train']):
        q=raw(base,s)
        a=np.split(q['states'],np.cumsum(q['lens'])[:-1])
        spans=[training_spans(v) for v in a]
        assert [[k for k,a,b in r] for r in spans]==list(map(targets,read_key(base,'train',s)))
        xx,nn=cut(q,spans)
        assert xx.shape==(6000,28,10)
        X[6000*i:6000*(i+1)]=xx
        lens.extend(nn);ys.extend(k for r in spans for k,a,b in r)
        print('Training segments',s,len(ys),flush=True)
    X.flush();del X
    np.savez(d/'train.npz',labels=ys,lengths=lens)

def find_paths(base,out):
    d=directory(base)
    with np.load(base/'models/lda_8.npz') as f:model={k:f[k] for k in f.files}
    with np.load(base/'normalization.npz') as f:p={k:f[k] for k in f.files}
    best=get(out/'lda_gmm8_dev.json')['chosen']
    with (out/'lda_gmm8_pred.csv').open() as f:original=list(csv.DictReader(f))
    records=[]
    for i,s in enumerate(G['test']):
        cache=d/f'test_{s:02d}.npz'
        plan=d/f'paths_{s:02d}.csv'
        if not cache.exists() or not plan.exists():
            q=raw(base,s)
            assert set(q)=={'x','ids','lens'}
            f=np.load(base/'lda'/f'{s:02d}.npy',mmap_mode='r')
            cost=emissions(f,model);del f
            scores=np.split(cost,np.cumsum(q['lens'])[:-1])
            rows=[dict(id=k) for k in q['ids']]
            arrays=dict(ids=q['ids'])
            for mode in ('free','fixed'):
                paths=decode(scores,p,best['scale'],best['bonus'],mode=='fixed',True)
                for j,path in enumerate(paths):
                    prev=original[i*1000+j]
                    assert prev['id']==rows[j]['id'] and prev[mode]==to_text([k for k,a,b in path])
                    rows[j][mode]=' '.join(f'{a}-{b}' for _,a,b in path)
                arrays[mode],arrays[mode+'_duration']=cut(q,paths)
                arrays[mode+'_count']=np.array(list(map(len,paths)),dtype='i4')
            del scores,cost
            save_predictions(plan,rows)
            np.savez(cache.with_suffix('.tmp.npz'),**arrays)
            cache.with_suffix('.tmp.npz').replace(cache)
            print('Matched GMM spans',s,len(arrays['free']),len(arrays['fixed']),flush=True)
        with plan.open() as f:records.extend(csv.DictReader(f))
    save_predictions(out/'segments.csv',records)

def learn_dictionary(X):
    rng=np.random.default_rng(192)
    sm=np.zeros(20);ss=np.zeros(20);samples=[]
    for j in range(0,len(X),2000):
        item=fv.patches(X[j:j+2000])
        sm+=item.sum(axis=(0,1));ss+=(item**2).sum(axis=(0,1))
        columns=rng.random(item.shape[:2]).argsort(axis=1)[:,:4]
        samples.append(item[np.arange(len(item))[:,None],columns].reshape(-1,20))
    n=len(X)*28
    mu=sm/n;sd=np.sqrt(np.maximum(ss/n-mu*mu,0.))+1.e-6
    t=np.concatenate(samples);del samples
    m=GaussianMixture(24,covariance_type='diag',reg_covar=.025,tol=.001,n_init=1,max_iter=100,random_state=192)
    m.fit((t-mu)/sd)
    return mu,sd,m

def train_fv(X,y,fit):
    dim=fv.D*4
    gram=np.zeros((dim,dim),'d');rhs=np.zeros((dim,C),'d')
    start=time.time()
    for j in range(0,len(X),2000):
        z=fv.encode(fv.patches(X[j:j+2000]),fit).astype('d')
        gram+=z.T@z;rhs+=z.T@(np.eye(C)[y[j:j+2000]]-1/C)
        if j%10000==0:print('Accumulated',j,round(time.time()-start,2),flush=True)
    k=fv.D
    whole=fv.solve(gram[:k,:k]/.6,rhs[:k]/np.sqrt(.6))
    return whole,fv.solve(gram,rhs)

def duration_model(durations,labels):
    # Approximate empirical joint frequencies, +/- two-frame Gaussian smoothing.
    x=np.zeros((int(durations.max())+1,C))
    np.add.at(x,(durations,labels),1)
    return gaussian_filter1d(x,2.,axis=0,mode='constant')+.0001*x.sum(0)/len(labels)

def predict(base,out,score_fn,names):
    rows={name:[] for name in names}
    mask=np.zeros((len(SLOTS),C),dtype=bool)
    for k,slot in enumerate(SLOTS):mask[k,[VOCAB.index(t) for t in slot.split()]]=True
    for s in G['test']:
        with np.load(directory(base)/f'test_{s:02d}.npz') as f:
            ids=f['ids']
            group={name:[dict(id=i) for i in ids] for name in names}
            for mode in ('free','fixed'):
                n=f[mode+'_count'];xx=f[mode];dd=f[mode+'_duration']
                assert len(n)==len(ids) and n.sum()==len(xx)==len(dd) and min(n)>=1
                outputs=score_fn(xx,dd)
                assert list(outputs)==names
                for name,score in outputs.items():
                    assert score.shape==(len(xx),C) and np.isfinite(score).all()
                    if mode=='fixed':
                        assert (n==6).all()
                        score=np.where(mask[None,:,:],score.reshape(-1,6,C),-np.inf).reshape(-1,C)
                    pred=score.argmax(1)
                    for row,tokens in zip(group[name],np.split(pred,np.cumsum(n)[:-1])):
                        row[mode]=to_text(tokens)
        for name in names:rows[name].extend(group[name])
        print('Predicted',names,s,flush=True)
    for name in names:
        path=out/f'{name}_pred.csv';save_predictions(path,rows[name])
        print('Predictions',name,len(rows[name]),hashfile(path),flush=True)

def data(base):
    d=directory(base);X=np.load(d/'x.npy',mmap_mode='r')
    with np.load(d/'train.npz') as f:y=f['labels'];dur=f['lengths']
    assert len(X)==len(y)==len(dur)==len(G['train'])*6000
    assert len(np.unique(y))==C
    return X,y,dur

def fisher(base,out):
    X,y,dur=data(base)
    start=time.time()
    mu,sd,g=learn_dictionary(X)
    print('Fitted dictionary',g.n_iter_,g.converged_,time.time()-start,flush=True)
    fit=mu,sd,g
    lengths=duration_model(dur,y)
    wg,wt=train_fv(X,y,fit)
    dest=base/'models/segment_fisher.npz'
    np.savez(dest,global_ridge=wg,time_ridge=wt,mu=mu,sd=sd,means=g.means_,variances=g.covariances_,
             weights=g.weights_,duration=lengths)
    dump(out/'segment_fisher_train.json',dict(n=len(y),weights_sha256=hashfile(dest),iterations=int(g.n_iter_),
            converged=bool(g.converged_),global_features=len(wg),time_features=len(wt)))
    def scores(X,t):
        values=[]
        for i in range(0,len(X),1000):
            z=fv.encode(fv.patches(X[i:i+1000]),fit)
            values.append((z[:,:fv.D]/np.sqrt(.6)@wg,z@wt))
        glob,loc=map(np.concatenate,zip(*values))
        return dict(segment_duration=lengths[np.minimum(t,len(lengths)-1)],segment_global=glob,segment_time=loc)
    predict(base,out,scores,['segment_duration','segment_global','segment_time'])

def recurrent(base,out):
    import networks as nn
    torch=nn.torch
    X,y,dur=data(base)
    z=np.empty((len(y),28,20),'f')
    for i in range(0,len(X),2000):z[i:i+2000]=fv.patches(X[i:i+2000])
    mu=z.mean(axis=(0,1),dtype='d')
    sm=np.zeros(20,'d')
    for i in range(0,len(z),2000):sm+=((z[i:i+2000]-mu)**2).sum(axis=(0,1))
    sd=np.sqrt(sm/(len(y)*28))+1.e-6
    for i in range(0,len(z),2000):z[i:i+2000]=(z[i:i+2000]-mu)/sd
    Z=torch.from_numpy(z)
    def build(name):
        net=nn.Digits(20,48)
        net.head[-1]=nn.nn.Linear(4*48,C)
        return net
    nn.build=build
    models={}
    for seed in (17,29,43):
        key=f'segment_gru_{seed}'
        path=base/'models'/f'{key}.pt';info=out/f'{key}_train.json'
        if not (path.exists() and info.exists()):
            t=time.time()
            meta=nn.train('gru',Z,y,seed,path)
            meta.update(n_train=len(y),weights_sha256=hashfile(path),mu=mu.tolist(),sd=sd.tolist())
            dump(info,meta)
            print('Fitted',key,len(y),round(time.time()-t,1),flush=True)
        assert hashfile(path)==get(info)['weights_sha256']
        net=build('gru')
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'));net.eval()
        models[key]=net
    del X,z,Z
    def scores(X,t):
        z=torch.from_numpy(((fv.patches(X)-mu)/sd).astype('f'))
        with torch.no_grad():
            return {key:torch.cat([net(batch) for batch in z.split(256)]).numpy() for key,net in models.items()}
    predict(base,out,scores,list(models))

if __name__=='__main__':
    base=Path(sys.argv[1]);out=Path(sys.argv[2]);name=sys.argv[3]
    out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(1,user_api='blas'):
        if name=='prep':prep(base)
        elif name=='paths':find_paths(base,out)
        elif name=='fisher':
            with threadpool_limits(1):fisher(base,out)
        elif name=='gru':recurrent(base,out)
        else:raise ValueError(name)

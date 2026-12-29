"""Classical state-conditional diagonal Gaussian and mixture recognizers for GRID."""
from decoder import *
from sklearn.cluster import KMeans
import tempfile,time,gc
KD=39
def terms(mu,var,w):
    inv=1./var
    const=np.log(w)-.5*np.sum(mu*mu*inv+np.log(var),axis=-1)
    return mu*inv,-.5*inv,const
def fit_state(x,k,seed):
    m=len(x);assert m>k
    x=np.array(x,dtype='d')
    init_var=np.maximum(x.var(0),.02)
    if k==1:
        return x.mean(0)[None,:],init_var[None,:],np.ones(1)
    rng=np.random.default_rng(seed)
    use=rng.choice(m,min(m,8192),replace=False)
    km=KMeans(k,n_init=1,max_iter=24,random_state=seed).fit(x[use])
    mu=km.cluster_centers_
    var=np.broadcast_to(init_var,(k,KD)).copy()
    w=np.ones(k)/k
    x2=x*x
    for _ in range(12):
        A,B,d=terms(mu,var,w)
        posterior=x@A.T+x2@B.T+d
        posterior-=posterior.max(1,keepdims=True)
        np.exp(posterior,out=posterior)
        posterior/=posterior.sum(1,keepdims=True)
        count=posterior.sum(0)
        ok=count>.01
        nk=np.maximum(count,.01)[:,None]
        avg=posterior.T@x/nk
        sq=posterior.T@x2/nk
        mu[ok]=avg[ok]
        var[ok]=np.maximum((sq-avg*avg)[ok],.02)
        w=(count+.05)/(m+k*.05)
    assert np.isfinite(mu).all() and (var>0).all() and abs(w.sum()-1)<1.e-6
    return mu,var,w
def train(base,tag,ks):
    out=base/'models'
    out.mkdir(exist_ok=True)
    counts=np.load(base/'normalization.npz')['counts'].astype(int)
    offset=np.r_[0,np.cumsum(counts)]
    pointer=offset[:-1].copy()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        feat=np.memmap(Path(tmp)/'frames.bin',mode='w+',shape=(sum(counts),KD),dtype='f')
        for j in G['train']:
            b=batch(base,j,tag)
            idx=np.argsort(b['states'],kind='stable')
            positions=np.r_[0,np.cumsum(np.bincount(b['states'],minlength=len(counts)))]
            for i,n in enumerate(np.diff(positions)):
                if n>0:
                    feat[pointer[i]:pointer[i]+n]=b['x'][idx[positions[i]:positions[i+1]]]
                    pointer[i]+=n
            del b
        assert (pointer==offset[1:]).all()
        feat.flush()
        result={k:[] for k in ks}
        start=time.time()
        for j in range(len(counts)):
            for k in ks:result[k].append(fit_state(feat[offset[j]:offset[j+1]],k,175+j))
            if j%25==0:print('Estimated',tag,j,round(time.time()-start,1),flush=True)
        del feat;gc.collect()
    for k,v in result.items():
        mean,var,w=map(np.stack,zip(*v))
        np.savez(out/f'{tag}_{k}.npz',mean=mean,var=var,weights=w)
def emissions(x,m):
    k=m['weights'].shape[-1]
    a,b,d=terms(m['mean'],m['var'],m['weights'])
    a=a.reshape(-1,KD).astype('f');b=b.reshape(-1,KD).astype('f');d=d.reshape(-1).astype('f')
    out=np.empty((len(x),PAUSE+1),'f')
    for i in range(0,len(x),1536):
        z=x[i:i+1536]
        g=z@a.T+(z*z)@b.T+d
        if k==1:ll=g
        else:
            g=g.reshape(len(z),PAUSE+1,k)
            h=g.max(2)
            g-=h[:,:,None]
            np.exp(g,out=g)
            ll=h+np.log(g.sum(2))
        out[i:i+len(z)]=ll-ll.max(1,keepdims=True)
    assert np.isfinite(out).all()
    return out
def run(base,output,tag,k):
    with np.load(base/'models'/f'{tag}_{k}.npz') as f:model={v:f[v] for v in f.files}
    with np.load(base/'normalization.npz') as f:params={v:f[v] for v in f.files}
    def scores(s,n):
        q=batch(base,s,tag)
        lens=q['lens'][:n];ids=q['ids'][:n]
        z=emissions(q['x'][:lens.sum()],model)
        return ids,np.split(z,np.cumsum(lens)[:-1])
    run_decoder(base,params,scores,output,f'{tag}_gmm{k}')
if __name__=='__main__':
    base=Path(sys.argv[1]);output=Path(sys.argv[2])
    with threadpool_limits(1):
        for tag,ks in [('dynamic',[1,8]),('lda',[8])]:
            if not all((base/'models'/f'{tag}_{k}.npz').exists() for k in ks):train(base,tag,ks)
            for k in ks:
                if not (output/f'{tag}_gmm{k}_pred.csv').exists():run(base,output,tag,k)

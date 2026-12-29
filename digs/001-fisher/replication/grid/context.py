"""Training-only normalization, context projection and shared state transitions."""
from prepare_grid import *
from scipy.linalg import eigh
G={'train':range(1,21),'dev':range(21,25),'test':range(25,35)}
def read_key(base,group,s):
    assert group==split(s)
    with (base/'keys'/group/f'{s:02d}.csv').open() as f:return list(csv.DictReader(f))
def raw(base,s):
    with np.load(base/split(s)/f'{s:02d}.npz') as z:return {k:z[k] for k in z.files}
def dif(x):
    p=np.pad(x,((2,2),(0,0)),mode='edge')
    return (p[3:-1]-p[1:-3]+2*(p[4:]-p[:-4]))*.1
def windows(data):
    # No frames are borrowed from a neighbouring utterance.
    X=data['x']
    stack=np.empty((len(X),117),'f')
    dyn=np.empty((len(X),39),'f')
    j=0
    for n in data['lens']:
        n=int(n);x=X[j:j+n]
        d=dif(x)
        dyn[j:j+n]=np.concatenate([x,d,dif(d)],axis=1)
        p=np.pad(x,((4,4),(0,0)),mode='edge')
        stack[j:j+n]=np.lib.stride_tricks.sliding_window_view(p,9,axis=0).transpose(0,2,1).reshape(n,-1)
        j+=n
    assert j==len(X)
    return dyn,stack
def estimate(base):
    n=0
    a=np.zeros(39);b=np.zeros(39)
    counts=np.zeros(PAUSE+1);visits=np.zeros_like(counts)
    sumx=np.zeros((len(counts),117));xx=np.zeros((117,117))
    nfiles=0
    for s in G['train']:
        r=raw(base,s)
        D,X=windows(r);target=r['states']
        nfiles+=len(r['lens'])
        n+=len(X)
        a+=D.sum(0,dtype='d');b+=np.square(D).sum(0,dtype='d')
        for j in range(0,len(X),24000):
            q=X[j:j+24000].astype('d')
            xx+=q.T@q
        counts+=np.bincount(target,minlength=len(counts))
        starts=np.r_[True,target[:-1]!=target[1:]]
        starts[np.cumsum(r['lens'])[:-1]]=True
        visits+=np.bincount(target[starts],minlength=len(counts))
        order=np.argsort(target,kind='stable')
        labels,start=np.unique(target[order],return_index=True)
        sumx[labels]+=np.add.reduceat(X[order],start,axis=0,dtype='d')
        print('Moment estimates group',s,n,flush=True)
    assert (counts>=visits).all() and (visits>0).all()
    mean=a/n
    sd=np.sqrt(np.maximum(b/n-mean**2,1.e-6))
    u=sumx.sum(0)/n;cov=xx/n-np.outer(u,u)
    v=np.sqrt(np.maximum(cov.diagonal(),1.e-6))
    T=cov/v[:,None]/v[None,:]
    Z=(sumx/counts[:,None]-u)/v
    B=Z.T@(Z*counts[:,None])/n
    within=T-B
    values,U=eigh(B,within+.03*np.eye(117))
    U=U[:,::-1][:,:39].copy()
    U/=np.sqrt((U.T@T@U).diagonal())[None,:]
    # Transition probabilities for self-loops, forward state moves and optional short pause.
    stay=(counts-visits+.5)/(counts+1.)
    pause=(visits[-1]+.5)/(nfiles*5+1.)
    prior=counts/counts.sum()
    assert 0<pause<1 and (prior>0).all()
    np.savez(base/'normalization.npz',mean=mean,std=sd,shift=u,scale=v,proj=U,eigs=values[-39:],
             stay=stay,pause=pause,prior=prior,counts=counts,visits=visits)
def apply(base):
    with np.load(base/'normalization.npz') as p:params={k:p[k].astype('f') for k in p.files}
    for group,numbers in G.items():
        for s in numbers:
            r=raw(base,s)
            d,x=windows(r)
            for tag in ('dynamic','lda'):
                if tag=='dynamic':Q=(d-params['mean'])/params['std']
                else:Q=((x-params['shift'])/params['scale'])@params['proj']
                assert Q.shape==(len(r['x']),39) and np.isfinite(Q).all()
                path=base/tag
                path.mkdir(exist_ok=True)
                np.save(path/f'{s:02d}.npy',Q)
            print('Projected group',s,flush=True)
def batch(base,s,tag):
    data=raw(base,s)
    data['x']=np.load(base/tag/f'{s:02d}.npy',mmap_mode='r')
    assert int(data['lens'].sum())==len(data['x'])
    return data
if __name__=='__main__':
    base=Path(sys.argv[1])
    with threadpool_limits(1):
        estimate(base);apply(base)

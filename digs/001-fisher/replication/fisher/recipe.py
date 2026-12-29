"""Speech analogue of the Fisher + ridge recipe. No neural features or test-key access."""
from pathlib import Path
import numpy as np
import time,sys,csv,json,hashlib,datetime
from scipy.linalg import cho_factor,cho_solve
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'extension'))
from transform import load_task, reduced, digest
K=24
D=K*(1+2*20)
def patches(cep):
    x=reduced(cep,10,.5).astype('d')
    p=np.pad(x,((0,0),(1,1),(0,0)),mode='edge')
    return np.concatenate([x,(p[:,2:]-p[:,:-2])*.5],axis=2)
def learn(P):
    avg=P.mean(axis=(0,1));std=P.std(axis=(0,1))+1.e-6
    rng=np.random.default_rng(192)
    indices=rng.random(P.shape[:2]).argsort(axis=1)[:,:4]
    train=P[np.arange(len(P))[:,None],indices].reshape(-1,P.shape[-1])
    g=GaussianMixture(K,covariance_type='diag',reg_covar=.025,tol=.001,n_init=1,max_iter=100,random_state=192)
    g.fit((train-avg)/std)
    return avg,std,g
def encode(P,fitted):
    avg,std,g=fitted
    mu=g.means_;var=g.covariances_;weights=g.weights_
    ans=np.empty((len(P),4*D),dtype='f')
    for start in range(0,len(P),128):
        x=(P[start:start+128]-avg)/std
        post=g.predict_proba(x.reshape(-1,x.shape[-1])).reshape(len(x),28,K)
        for j,(lo,hi) in enumerate([(0,28),(0,12),(8,20),(16,28)]):
            X=x[:,lo:hi]
            a=post[:,lo:hi].transpose(0,2,1)/(hi-lo)
            mass=a.sum(axis=2)
            one=a@X
            two=a@(X*X)
            h0=(mass-weights)/np.sqrt(weights)
            h1=(one-mass[:,:,None]*mu)/np.sqrt(var*weights[:,None])
            h2=((two-2*mu*one+mass[:,:,None]*mu**2)/var-mass[:,:,None])/np.sqrt(2*weights[:,None])
            h=np.concatenate([h0[:,:,None],h1,h2],axis=2).reshape(len(x),-1)
            h=np.sign(h)*np.sqrt(np.abs(h))
            h/=np.maximum(np.linalg.norm(h,axis=1)[:,None],1.e-8)
            ans[start:start+len(x),j*D:(j+1)*D]=h*np.sqrt(.6 if j==0 else .4/3)
    assert np.isfinite(ans).all()
    return ans
def solve(A,B):
    mat=np.asfortranarray(A,dtype='d')
    mat.ravel(order='F')[::1+len(mat)]+=.25
    return cho_solve(cho_factor(mat,overwrite_a=True,check_finite=True),B)
def gram(X):
    # one block in memory at a time
    a=np.zeros((X.shape[1],X.shape[1]),'d')
    for i in range(0,len(X),2500):
        m=X[i:i+2500].astype('d')
        a+=m.T@m
    return a
def hidden(s,k):
    z=np.delete(s,k,axis=1)
    z-=z.mean(1,keepdims=True)
    return z/(np.sqrt(np.mean(z*z,axis=1,keepdims=True))+1.e-5)
def logpdf(X,at):
    m=X.mean(0)
    center=X-m
    cov=(center.T@center)/len(X)+.25*np.eye(X.shape[1])
    y=at-m
    return -.5*(np.linalg.slogdet(cov)[1]+np.sum(y*np.linalg.solve(cov,y.T).T,axis=1))
def check_other(oof,y,raw):
    negative=np.argsort(-oof,axis=1)[:,:2]
    test_top=np.argsort(-raw,axis=1)[:,:2]
    score=raw/(raw.std(1,keepdims=True)+1.e-6)
    pairs=[]
    for k in range(oof.shape[1]):
        pos=y==k
        neg=(~pos)&(negative==k).any(axis=1)
        pairs.append([int(pos.sum()),int(neg.sum())])
        assert min(pairs[-1])>5
        z=hidden(oof,k)
        rows=(test_top==k).any(axis=1)
        q=hidden(raw[rows],k)
        change=logpdf(z[pos],q)-logpdf(z[neg],q)
        score[rows,k]+=.10*np.clip(change,-3.,3.)
    return score.argmax(1),pairs
def classify(X,y,test,groups):
    C=len(np.unique(y))
    Y=np.eye(C)[y]-1./C
    A=gram(X);B=X.T@Y
    w1=solve(A[:D,:D]/.6,B[:D]/np.sqrt(.6))
    s1=(test[:,:D]/np.sqrt(.6))@w1
    s=test@solve(A,B)
    result={'fisher_global':s1.argmax(1),'fisher_time':s.argmax(1)}
    info={}
    if groups is not None:
        labels,idx=np.unique(groups,return_inverse=True)
        fold=np.random.default_rng(976).permutation(len(labels))[idx]%3
        oof=np.zeros_like(Y)
        for k in range(3):
            mask=fold==k
            assert not set(groups[mask])&set(groups[~mask])
            Q=X[mask]
            # Only labels from the other two folds enter the held-out prediction.
            w=solve(A-gram(Q),X[~mask].T@Y[~mask])
            oof[mask]=Q@w
            print('OOF',k,len(Q),flush=True)
        result['fisher_review'],info['positive_negative_counts']=check_other(oof,y,s)
        info['changed']=int((result['fisher_time']!=result['fisher_review']).sum())
    return result,info
def main(base,tag,out):
    start=time.time()
    tr,y,te,ids=load_task(base,tag)
    if tag=='mini':
        with (base/tag/'train_labels.csv').open() as f:labels=list(csv.DictReader(f))
        with np.load(base/tag/'train.npz') as d:assert [r['id'] for r in labels]==list(d['ids'])
        groups=np.array([r['group'] for r in labels])
    elif tag=='arabic':groups=None
    else:groups=np.arange(len(y))//500
    x=patches(tr['cep'])
    f=learn(x);print(tag,'dictionary',f[2].converged_,f[2].n_iter_,round(time.time()-start,1),flush=True)
    X=encode(x,f);Z=encode(patches(te['cep']),f)
    print(tag,'encoded',X.shape,Z.shape,round(time.time()-start,1),flush=True)
    res,meta=classify(X,y,Z,groups)
    root=Path(__file__).resolve().parents[1]
    saved=['fisher/recipe.py','fisher/plan.md','extension/transform.py','blind/data.py','front.py','features.py']
    out.mkdir(parents=True,exist_ok=True)
    file=out/f'guesses_{tag}.csv'
    with file.open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['id',*res]);w.writerows(zip(ids,*res.values()))
    seal=dict(tag=tag,n=len(ids),train_n=len(y),prediction_sha256=digest(file),meta=meta,
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),scripts={n:digest(root/n) for n in saved},
        converged=bool(f[2].converged_),iterations=int(f[2].n_iter_))
    (out/f'seal_{tag}.json').write_text(json.dumps(seal,indent=2))
    print(tag,'sealed',len(ids),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(1):main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))

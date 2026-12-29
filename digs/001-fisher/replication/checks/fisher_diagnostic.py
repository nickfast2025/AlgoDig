"""Post-score audit of Fisher features. Keep the original classifier and prediction IDs."""
from common import *
from scipy.linalg import cho_factor,cho_solve
import gc
def local(x,mode):
    if mode=='base':return patches(x)
    a=reduced(x,10,1. if mode=='full' else .5).astype('d')
    if mode=='static':return a
    if mode.startswith('mix'):
        rng=np.random.default_rng(2843 if mode=='mix_tr' else 2844)
        a=np.take_along_axis(a,rng.random(a.shape[:2]).argsort(1)[:,:,None],axis=1)
    b=np.pad(a,((0,0),(1,1),(0,0)),mode='edge')
    return np.concatenate([a,(b[:,2:]-b[:,:-2])*.5],axis=2)
def matrices(P,fitted):
    if P.shape[2]==20:return encode(P,fitted)
    # Same Fisher construction for 10 static items, with no derivative.
    avg,std,g=fitted;mu=g.means_;var=g.covariances_;w=g.weights_
    d0=len(w)*(1+2*P.shape[2]);out=np.empty((len(P),4*d0),'f')
    for i in range(0,len(P),128):
        x=(P[i:i+128]-avg)/std
        q=g.predict_proba(x.reshape(-1,x.shape[2])).reshape(len(x),28,-1)
        for j,(a,b) in enumerate([(0,28),(0,12),(8,20),(16,28)]):
            Q=q[:,a:b].transpose(0,2,1)/(b-a);v=x[:,a:b];M=Q.sum(2);one=Q@v;two=Q@(v*v)
            h0=(M-w)/np.sqrt(w)
            h1=(one-M[:,:,None]*mu)/np.sqrt(var*w[:,None])
            h2=((two-2*mu*one+M[:,:,None]*mu**2)/var-M[:,:,None])/np.sqrt(2*w[:,None])
            h=np.concatenate([h0[:,:,None],h1,h2],2).reshape(len(x),-1)
            h=np.sign(h)*np.sqrt(np.abs(h))
            out[i:i+len(x),j*d0:(j+1)*d0]=h/np.maximum(np.linalg.norm(h,axis=1)[:,None],1.e-8)*np.sqrt(.6 if j==0 else .4/3)
    return out
def shuffled(g,X,Z,y,groups,out):
    allanswers=[]
    for first in range(63001,63101,20):
        permutations=[]
        for seed in range(first,first+20):
            shuffled=y.copy();rng=np.random.default_rng(seed)
            for k in np.unique(groups):shuffled[groups==k]=rng.permutation(y[groups==k])
            permutations.append(shuffled)
        target=(np.eye(10)[np.array(permutations).T]-.1).reshape(len(y),-1)
        rhs=X.T@target
        V=cho_solve(g,rhs)
        scores=(Z@V).reshape(len(Z),20,10)
        allanswers.append(scores.argmax(2).astype('i1'))
    return np.concatenate(allanswers,1)
def check(base,out):
    st=time.time()
    tr,y,group,_=training(base/'blind'/'input',base/'blind'/'train','main',('cep',))
    batches=[test_array(base/'blind'/'input',k,('cep',)) for k in range(25,61)]
    ids=np.concatenate([v for v,_ in batches])
    test=np.concatenate([v['cep'] for _,v in batches])
    del batches
    answers={}
    for mode in ('base','full','static','mix'):
        a=local(tr['cep'],mode if mode!='mix' else 'mix_tr')
        f=learn(a)
        X=matrices(a,f);width=X.shape[1]//4
        A=gram(X);B=X.T@(np.eye(10)[y]-.1)
        vg=solve(A[:width,:width]/.6,B[:width]/np.sqrt(.6))
        A.ravel()[::1+len(A)]+=.25
        G=cho_factor(A,check_finite=True);del A
        V=cho_solve(G,B)
        for cond in (['clean','band','noise'] if mode in ('base','full') else ['clean']):
            if cond=='clean':u=test
            else:
                tmp=[]
                for k in range(25,61):
                    with np.load(base/'corrupt'/f'{k:02d}.npz') as r:
                        assert list(r['ids'])==list(ids[(k-25)*500:(k-24)*500])
                        tmp.append(r[cond+'_cep'])
                u=np.concatenate(tmp)
            Z=matrices(local(u,mode if mode!='mix' else 'mix_te'),f)
            answers[mode+'_'+cond+'_global']=((Z[:,:width]/np.sqrt(.6))@vg).argmax(1)
            answers[mode+'_'+cond+'_time']=(Z@V).argmax(1)
            if mode=='base' and cond=='clean':
                ref=read(out.parent/'fisher_results'/'guesses_main.csv')
                assert [r['id'] for r in ref]==list(ids)
                for k in ('global','time'):
                    assert np.array_equal(answers['base_clean_'+k],[int(r['fisher_'+k]) for r in ref])
                perms=shuffled(G,X,Z,y,group,out)
                print('Both published versions independently reproduced',flush=True)
            del Z
            print(mode,cond,round(time.time()-st,2),flush=True)
        del X,G;gc.collect()
    output(out,'fisher_diagnostic',ids,answers)
    truths=truth('main',out)
    gt=np.array([truths[k] for k in ids])
    hits=(perms==gt[:,None]).reshape(36,500,100).sum(1)
    with (out/'fisher_shuffles.csv').open('w',newline='') as file:
        w=csv.writer(file);w.writerow(['seed','hits_18000',*['speaker_'+str(s) for s in range(25,61)]])
        for k in range(100):w.writerow([63001+k,hits[:,k].sum(),*hits[:,k]])
    print('Permutation mean and range',hits.mean()/500,hits.sum(0).min()/18000,hits.sum(0).max()/18000,flush=True)
    rates(out,'fisher_diagnostic',truths)
if __name__=='__main__':
    with threadpool_limits(1):check(Path(sys.argv[1]),Path(sys.argv[2]))


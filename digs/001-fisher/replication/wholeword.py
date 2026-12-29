"""A small whole-digit left-to-right GMM-HMM. NumPy implementation of Baum-Welch.
Start and end states are fixed. Each step may stay or advance one state.
No deep learning library is used by this recognizer.
"""
from pathlib import Path
import csv,sys,time
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from front import reduced

class WholeWord:
    def __init__(self,states=7,mixtures=4,iterations=10):
        self.S=states
        self.M=mixtures
        self.iters=iterations

    def update(self,frames,w):
        c=w.sum(0)+1e-9
        mu=(w.T@frames)/c[:,None]
        self.var=np.maximum((w.T@(frames**2))/c[:,None]-mu**2,self.floor)
        self.mu=mu
        cm=c.reshape(self.S,self.M)+.02
        self.logw=np.log(cm/cm.sum(1,keepdims=True)).ravel()
    def emission(self,x):
        n,t,d=x.shape
        y=x.reshape(-1,d)
        inv=1/self.var
        g=(y@(self.mu*inv).T-.5*(y*y)@inv.T+
           self.logw-.5*np.sum(self.mu**2*inv+np.log(2*np.pi*self.var),axis=1))
        g=g.reshape(n,t,self.S,self.M)
        return g,np.logaddexp.reduce(g,axis=-1)
    def forward(self,e):
        n,t,s=e.shape
        A=np.full_like(e,-np.inf)
        A[:,0,0]=e[:,0,0]
        for i in range(1,t):
            h=A[:,i-1]+self.stay
            h[:,1:]=np.logaddexp(h[:,1:],A[:,i-1,:-1]+self.move)
            A[:,i]=h+e[:,i]
        return A
    def expectation(self,x):
        n,t,d=x.shape
        g,e=self.emission(x)
        A=self.forward(e)
        Z=A[:,-1,-1,None]
        B=np.full_like(A,-np.inf)
        B[:,-1,-1]=0
        counts=np.zeros(self.S-1)
        for i in range(t-2,-1,-1):
            future=B[:,i+1]+e[:,i+1]
            B[:,i]=self.stay+future
            B[:,i,:-1]=np.logaddexp(B[:,i,:-1],self.move+future[:,1:])
            counts+=np.exp(A[:,i,:-1]+self.stay[:-1]+future[:,:-1]-Z).sum(0)
        post=np.exp(A+B-Z[:,:,None])
        w=(post[:,:,:,None]*np.exp(g-e[:,:,:,None])).reshape(n*t,-1)
        assert np.max(np.abs(w.sum(axis=1)-1.))<1e-5
        # One outgoing advance from each non-final state per sequence.
        p=(counts+.1)/(counts+n+.2)
        self.stay=np.log(np.r_[p,1.])
        self.move=np.log1p(-p)
        return w,float(np.mean(Z))

    def fit(self,x):
        x=x.astype('d')
        n,t,d=x.shape
        f=x.reshape(-1,d)
        self.floor=.04*np.var(f,axis=0)+1e-4
        w=np.zeros((n*t,self.S*self.M))
        for s,r in enumerate(np.array_split(np.arange(t),self.S)):
            rows=(np.arange(n)[:,None]*t+r[None,:]).ravel()
            km=KMeans(self.M,random_state=17,n_init=1,max_iter=30).fit(f[rows])
            w[rows,s*self.M+km.labels_]=1.
        self.update(f,w)
        self.stay=np.log(np.r_[np.full(self.S-1,1.-self.S/t),1.])
        self.move=np.full(self.S-1,np.log(self.S/t))
        self.history=[]
        for _ in range(self.iters):
            w,ll=self.expectation(x)
            self.history.append(ll)
            self.update(f,w)
        assert np.isfinite(self.history).all()
        return self
    def score(self,x):
        g,e=self.emission(x.astype('d'))
        return self.forward(e)[:,-1,-1]
def train_bank(x,y):
    return [WholeWord().fit(x[y==k]) for k in range(10)]
def classify_bank(bank,x):
    scores=np.column_stack([clf.score(x) for clf in bank])
    return scores.argmax(axis=1)
def fsdd(source,out):
    p=np.load(source)
    who,y=p['spk'],p['y']
    x=reduced(p['features'],10,.5)
    start=time.time()
    pred=np.full(len(y),-1)
    for s in np.unique(who):
        mask=who==s
        bank=train_bank(x[~mask],y[~mask])
        pred[mask]=classify_bank(bank,x[mask])
        print(s,(pred[mask]==y[mask]).mean(),round(time.time()-start,1),flush=True)
    print('total',(pred==y).sum(),(pred==y).mean(),flush=True)
    with open(out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['name','y','gmm_hmm_50pct'])
        w.writerows(zip(p['names'],y,pred))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        fsdd(*sys.argv[1:3])

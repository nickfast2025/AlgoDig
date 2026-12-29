"""Classical recognizers. Each outer fold holds out one entire speaker."""
from pathlib import Path
from features import enhanced
import numpy as np
from sklearn.svm import SVC
from scipy.ndimage import gaussian_filter1d
import sys,time,csv
from threadpoolctl import threadpool_limits

def align(X,templates,band=5):
    # Vectorized DTW, squared local Euclidean distance. Equal grid and path endpoints.
    n,T,d=X.shape
    B=templates.reshape(-1,d)
    B2=np.sum(templates**2,axis=2)
    out=[]
    for j in range(0,n,40):
        A=X[j:j+40]
        C=(A.reshape(-1,d)@B.T).reshape(len(A),T,len(templates),T)
        C=((-2*C)+np.sum(A*A,axis=2)[:,:,None,None]+B2[None,None,:,:]).transpose(1,3,0,2).copy()
        buf=np.full((T+1,len(A),len(templates)),np.inf,dtype=np.float32)
        buf[0]=0
        for i in range(T):
            row=np.full_like(buf,np.inf)
            for k in range(max(0,i-band),min(T,i+band+1)):
                row[k+1]=C[i,k]+np.minimum(np.minimum(buf[k],buf[k+1]),row[k])
            buf=row
        out.append(buf[-1])
    return np.concatenate(out)

def template_predict(x,who,y,tr,te):
    # Average 50 time-normalized examples of one digit from each training speaker.
    templates=np.stack([x[tr[(who[tr]==s)&(y[tr]==d)]].mean(0)
                        for s in np.unique(who[tr]) for d in range(10)])
    v=x[te]
    straight=((v[:,None]-templates[None])**2).sum((2,3))
    warped=align(v,templates)
    return [C.argmin(axis=1)%10 for C in (straight,warped)]

def unit(x):
    return x / np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-7)
def kernels(x):
    # Compare utterances at whole-word and syllable scales. Kernels have unit diagonal.
    n=len(x)
    def single(u):
        u=unit(u.reshape(n,-1));return np.exp(2.0*(u@u.T-1))
    X=single(x)
    Z=0
    for a in [0,6,12,18]:
        Z=Z+.25*single(x[:,a:a+10])
    return X,.50*X+.35*Z+.15*single(gaussian_filter1d(x[:,:,:13],1.8,axis=1))

def classify(kernel,y,tr,te):
    clf=SVC(C=10.,kernel='precomputed')
    clf.fit(kernel[np.ix_(tr,tr)],y[tr])
    return clf.predict(kernel[np.ix_(te,tr)])
def run(source,out,number=50):
    p=np.load(source)
    who=p['spk']; y=p['y']; F=p['features']; n=len(y)
    orig=F[:,:,1:14]
    X=enhanced(F)
    start=time.time()
    with threadpool_limits(limits=3):
        K,blend=kernels(X)
        preds=np.full((n,6),-1)
        for sp in np.unique(who):
            tr=np.where((who!=sp)&(p['index']<number))[0]
            te=np.where(who==sp)[0]
            ps=template_predict(orig,who,y,tr,te)+template_predict(X,who,y,tr,te)
            ps+=[classify(ke,y,tr,te) for ke in (K,blend)]
            preds[te]=np.stack(ps,axis=1)
            print(sp,(preds[te]==y[te,None]).mean(0).round(3),round(time.time()-start,1),flush=True)
    print('overall',number,(preds==y[:,None]).mean(0).round(5),flush=True)
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with (out/f'classic_{number}.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['name','y','plain','DTW','norm','norm_DTW','SVM','multi_SVM'])
        w.writerows(zip(p['names'],p['y'],*preds.T))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 50)

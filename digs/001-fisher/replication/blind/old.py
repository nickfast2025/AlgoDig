"""Old baselines, matched multiscale SVM, and shortcut controls.
Scores are not computed here. Each test batch exposes only acoustic arrays.
"""
from data import *
from wholeword import train_bank,classify_bank
from classic import unit,template_predict
from front import reduced
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import time,argparse, gc
from tempfile import TemporaryDirectory

def gram(x,z,local=True):
    def expk(a,b):
        left=unit(a.reshape(len(a),-1));right=unit(b.reshape(len(b),-1))
        return np.exp(1.5*(left@right.T-1.))
    g=expk(x,z)
    if not local:return g
    return .6*g+sum(expk(x[:,i:i+12],z[:,i:i+12]) for i in (0,8,16))*(.4/3)
def permute(x,seed):
    rng=np.random.default_rng(seed)
    return rng.permuted(np.broadcast_to(np.arange(x.shape[1]),x.shape[:2]).copy(),axis=1)
def fperm(x,seed):
    return np.take_along_axis(x,permute(x,seed)[:,:,None],axis=1)
def make_svc(X,y,local,tmp,extra=None):
    n=len(y)
    # File-backed array limits peak private memory on the 12,000-example arm.
    with TemporaryDirectory(dir=tmp) as work:
        matrix=np.memmap(Path(work)/'kernel.dat',shape=(n,n),dtype='float64',mode='w+')
        for i in range(0,n,160):matrix[i:i+160]=gram(X[i:i+160],X,local)
        matrix.flush()
        ret=[]
        for target in ([y] if extra is None else [y,extra]):
            clf=SVC(C=10.,kernel='precomputed',cache_size=96)
            clf.fit(matrix,target)
            assert clf.fit_status_==0
            ret.append(clf)
        del matrix
        gc.collect()
    return ret
def infer(clf,features,reference,local):
    ans=[]
    for start in range(0,len(features),100):
        ans.append(clf.predict(gram(features[start:start+100],reference,local)))
    return np.concatenate(ans)
def run(base,arm,lo,hi):
    t0=time.time()
    train,y,s,trainids=training(base/'input',base/'train',arm,('cep','lengths'))
    testnums=list(range(max(lo,ARMS[arm][1]),hi+1))
    assert testnums
    folder=base/'guesses'/arm
    folder.mkdir(exist_ok=True,parents=True)
    outputs={num:{} for num in testnums}
    cx=train['cep'];x=reduced(cx,10,.5)
    coef={'svm':.5,'cmn_svm':1.,'raw_svm':0.,'whole_svm':.5}
    who=np.unique(s);n=len(y)
    if arm=='small':coef['time_shuffle']=.5
    for tag,alpha in coef.items():
        local=tag!='whole_svm'
        r=reduced(cx,10,alpha)
        if tag=='time_shuffle':r=fperm(r,61817)
        extra=None
        if tag=='svm' and arm=='small':
            extra=y.copy();gen=np.random.default_rng(61817)
            for group in who:extra[s==group]=gen.permutation(y[s==group])
        fitted=make_svc(r,y,local,base,extra)
        print('Fit',arm,tag,'support vectors',len(fitted[0].support_),round(time.time()-t0,2),flush=True)
        for num in testnums:
            ids,te=test_array(base/'input',num,('cep',))
            assert not trainids.intersection(ids)
            u=reduced(te['cep'],10,alpha)
            if tag=='time_shuffle':u=fperm(u,61817+num)
            outputs[num][tag]=infer(fitted[0],u,r,local)
            if extra is not None:outputs[num]['label_shuffle']=infer(fitted[1],u,r,local)
        del fitted
    # Fixed seven-state Gaussian-mixture HMM for each word.
    bank=train_bank(x,y)
    print('Fit',arm,'GMM-HMM',round(time.time()-t0,2),flush=True)
    scalemean=train['lengths'].mean(0)
    scalesd=train['lengths'].std(0)+1e-6
    duration=SVC(C=10.,kernel='rbf',cache_size=64).fit((train['lengths']-scalemean)/scalesd,y)
    for num in testnums:
        ids,te=test_array(base/'input',num,('cep','lengths'))
        assert not trainids.intersection(ids)
        xt=reduced(te['cep'],10,.5)
        results=outputs[num]
        results['duration']=duration.predict((te['lengths']-scalemean)/scalesd)
        results['hmm']=classify_bank(bank,xt)
        # template_predict computes only the training means and compares each test row independently
        part=[[],[]]
        for i in range(0,len(xt),100):
            q=xt[i:i+100]
            a,b=template_predict(np.concatenate([x,q]),s,y,np.arange(n),np.arange(n,n+len(q)))
            part[0].append(a);part[1].append(b)
        results['template']=np.concatenate(part[0]);results['dtw']=np.concatenate(part[1])
        write_data(folder/f'{num:02d}_classic.csv',ids,results)
        print('predicted',arm,num,round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('base',type=Path);ap.add_argument('arm',choices=list(ARMS))
    ap.add_argument('--lo',type=int,default=1);ap.add_argument('--hi',type=int,default=60)
    args=ap.parse_args()
    with threadpool_limits(limits=1):
        run(args.base,args.arm,args.lo,args.hi)

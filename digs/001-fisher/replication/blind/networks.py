"""Train a fixed small recurrent or keyword CNN on anonymized input, never on test recordings."""
import argparse, time, sys, pathlib, json, csv
from data import *
from front import reduced
from gru import torch,nn,F,Digits,manual,pwl
from threadpoolctl import threadpool_limits

class LongShort(Digits):
    def __init__(self):
        super().__init__(10,48)
        self.rnn=nn.LSTM(10,48,batch_first=True,bidirectional=True)
class KWConv(nn.Module):
    """Compact depthwise-separable 2-D CNN. Input B x 40 mel bins x 48 times."""
    def __init__(self):
        super().__init__()
        units=48
        layers=[nn.Conv2d(1,units,(4,10),(2,2),(1,4),bias=False),nn.BatchNorm2d(units),nn.ReLU()]
        for i in range(4):
            layers.extend([nn.Conv2d(units,units,3,stride=2 if i==1 else 1,padding=1,groups=units,bias=False),
                           nn.BatchNorm2d(units),nn.ReLU(),nn.Conv2d(units,units,1,bias=False),
                           nn.BatchNorm2d(units),nn.ReLU()])
        layers.extend([nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.15),nn.Linear(units,10)])
        self.layers=nn.Sequential(*layers)
    def forward(self,x):
        return self.layers(x[:,None].contiguous(memory_format=torch.channels_last))
class TimeBlock(nn.Module):
    def __init__(self,c,h):
        super().__init__()
        self.main=nn.Sequential(nn.Conv1d(c,h,9,2,4,bias=False),nn.BatchNorm1d(h),nn.ReLU(),
                                nn.Conv1d(h,h,9,1,4,bias=False),nn.BatchNorm1d(h))
        self.skip=nn.Sequential(nn.Conv1d(c,h,1,2,bias=False),nn.BatchNorm1d(h))
    def forward(self,x):
        return F.relu(self.main(x)+self.skip(x))
class KWResidual(nn.Module):
    """Small temporal residual model inspired by TC-ResNet."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv1d(40,16,3,padding=1,bias=False),nn.BatchNorm1d(16),nn.ReLU(),
             TimeBlock(16,24),TimeBlock(24,32),TimeBlock(32,48),nn.AdaptiveAvgPool1d(1),
             nn.Flatten(),nn.Dropout(.2),nn.Linear(48,10))
    def forward(self,x):return self.layers(x)
NAMES=('gru','lstm','tc','dscnn','gru_cmn')
def build(name):
    if name in ('gru','gru_cmn'):return Digits(10,48)
    if name=='lstm':return LongShort()
    if name=='tc':return KWResidual()
    if name=='dscnn':return KWConv().to(memory_format=torch.channels_last)
    raise KeyError(name)
def inputs(name,X):
    return torch.from_numpy(X['mel'] if name in ('tc','dscnn') else reduced(X['cep'],10,1. if name=='gru_cmn' else .5))
def train(name,X,y,seed,dest):
    torch.manual_seed(seed)
    net=build(name)
    seq=name in ('gru','gru_cmn','lstm')
    epochs=22 if seq else 30
    opt=torch.optim.AdamW(net.parameters(),lr=.004 if seq else .003,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00035 if seq else .0001)
    B=torch.from_numpy(y).long()
    progress=[]
    for ep in range(epochs):
        net.train(); losses=0.
        for batch in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            logits=net(X[batch]);loss=F.cross_entropy(logits,B[batch],label_smoothing=.03)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            losses+=loss.item()*len(batch)
        schedule.step()
        progress.append(losses/len(y))
        assert np.isfinite(progress[-1])
    torch.save(net.state_dict(),dest.with_suffix('.tmp'))
    dest.with_suffix('.tmp').replace(dest)
    return dict(parameters=sum(p.numel() for p in net.parameters()),epochs=epochs,training_loss=progress,seed=seed)
def train_arm(base,arm,names):
    X,y,s,ids=training(base/'input',base/'train',arm,('cep','mel'))
    modeldir=base/'models'/arm;modeldir.mkdir(exist_ok=True,parents=True)
    for name in names:
        tx=inputs(name,X)
        for seed in SEEDS:
            dest=modeldir/f'{name}-{seed}.pt'
            if dest.exists() and dest.with_suffix('.json').exists():continue
            start=time.time()
            info=train(name,tx,y,seed,dest)
            info.update(arm=arm,model=name,seconds=time.time()-start,weights_sha256=digest(dest),n=len(y))
            dest.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
            print(arm,name,seed,info['parameters'],'train loss',round(info['training_loss'][-1],4),'seconds',round(info['seconds'],1),flush=True)
def evaluate(net,tx,isgru):
    with torch.no_grad():
        truth=net(tx)
        result={'pred':truth.argmax(1).numpy()}
        if isgru:
            check=manual(net,tx,torch.sigmoid)
            assert (truth-check).abs().max().item()<1.e-4
            assert (truth.argmax(1)==check.argmax(1)).all()
            result['hard']=manual(net,tx,F.hardsigmoid).argmax(1).numpy()
            result['pwl16']=manual(net,tx,pwl).argmax(1).numpy()
    return result
def predict_arm(base,arm,lo,hi,names):
    # Does not open answer keys or training data.
    models={}
    for name in names:
        for seed in SEEDS:
            path=base/'models'/arm/f'{name}-{seed}.pt'
            assert json.loads(path.with_suffix('.json').read_text())['weights_sha256']==digest(path)
            net=build(name);net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
            models[(name,seed)]=net.eval()
    folder=base/'guesses'/arm;folder.mkdir(exist_ok=True,parents=True)
    st=time.time()
    for num in range(max(lo,ARMS[arm][1]),hi+1):
        ids,features=test_array(base/'input',num,('cep','mel'))
        dct={}
        for name in names:
            tx=inputs(name,features)
            for seed in SEEDS:
                values=evaluate(models[name,seed],tx,name=='gru')
                for k,v in values.items():dct[(name if k=='pred' else k)+'_'+str(seed)]=v
        tag='nets' if tuple(names)==NAMES else 'part-'+'-'.join(names)
        write_data(folder/f'{num:02d}_{tag}.csv',ids,dct)
        print(arm,tag,num,round(time.time()-st,1),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('base',type=Path);ap.add_argument('command',choices=['train','predict'])
    ap.add_argument('arm',choices=list(ARMS))
    ap.add_argument('--names',nargs='+',choices=NAMES,default=list(NAMES))
    ap.add_argument('--lo',type=int,default=1);ap.add_argument('--hi',type=int,default=60)
    args=ap.parse_args()
    with threadpool_limits(limits=1,user_api='blas'):
        if args.command=='train':train_arm(args.base,args.arm,args.names)
        else:predict_arm(args.base,args.arm,args.lo,args.hi,args.names)

"""Train bidirectional GRU; swap its sigmoid gates at evaluation only."""
import os,sys, time, csv, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import enhanced
from front import reduced

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
class Digits(nn.Module):
    def __init__(self,d=40,h=48):
        super().__init__()
        self.rnn=nn.GRU(d,h,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.LayerNorm(4*h),nn.Dropout(.25),nn.Linear(4*h,10))
    def readout(self,z):
        return self.head(torch.cat([z.mean(1),z.amax(1)],dim=-1))
    def forward(self,x):
        return self.readout(self.rnn(x)[0])

# Positive half of a mirror-symmetric piecewise linear sigmoid.
K=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,8.])
V=torch.sigmoid(K);V[-1]=1.
def pwl(x):
    v=x.abs().clamp_max(8.)
    i=torch.bucketize(v,K[1:-1])
    t=V[i]+(v-K[i])*(V[i+1]-V[i])/(K[i+1]-K[i])
    return torch.where(x<0,1.-t,t)
def manual(model, x, gate):
    """PyTorch GRU convention: r gates the hidden affine output."""
    zs=[]
    for suffix in ['','_reverse']:
        gi=lambda k:getattr(model.rnn,k+'_l0'+suffix)
        xt=x.flip(1) if suffix else x
        wx=F.linear(xt,gi('weight_ih'),gi('bias_ih')).transpose(0,1)
        h=x.new_zeros(len(x),model.rnn.hidden_size)
        seq=[]
        for a in wx:
            b=F.linear(h,gi('weight_hh'),gi('bias_hh'))
            ar,az,an=a.chunk(3,1)
            br,bz,bn=b.chunk(3,1)
            r,z=gate(ar+br),gate(az+bz)
            n=torch.tanh(an+r*bn)
            h=n+z*(h-n)
            seq.append(h)
        zs.append(torch.stack(seq[::-1] if suffix else seq,1))
    return model.readout(torch.cat(zs,dim=2))

def run(source,out,number=50,seeds=(17,29,43),front='full'):
    p=np.load(source)
    X=torch.from_numpy((enhanced if front=='full' else reduced)(p['features']))
    y=torch.from_numpy(p['y']).long()
    who=p['spk']
    st=time.time()
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    print('Torch',torch.__version__,'parameters',sum(t.numel() for t in Digits(X.shape[2]).parameters()),flush=True)
    if front=='nested':
        with (out/'inner.csv').open() as f: rows=list(csv.DictReader(f))
        coeff={sp:max([r for r in rows if r['outer_held_out']==sp],key=lambda r:float(r['inner_accuracy']))['mean_subtraction'] for sp in np.unique(who)}
    for seed in seeds:
        preds=np.full((len(y),3),-1)
        for speaker in np.unique(who):
            if front=='nested':X=torch.from_numpy(reduced(p['features'],10,float(coeff[speaker])))
            torch.manual_seed(seed)
            tr=np.where((who!=speaker)&(p['index']<number))[0]
            te=np.where(who==speaker)[0]
            net=Digits(X.shape[2])
            opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
            epochs=22 if number==50 else 54
            scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00035)
            for epoch in range(epochs):
                net.train()
                for batch in torch.as_tensor(tr)[torch.randperm(len(tr))].split(128 if number==50 else 32):
                    opt.zero_grad(set_to_none=True)
                    logits=net(X[batch])
                    loss=F.cross_entropy(logits,y[batch],label_smoothing=.03)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step()
                scheduler.step()
            net.eval()
            with torch.no_grad():
                truth=net(X[te]); check=manual(net,X[te],torch.sigmoid)
                err=(truth-check).abs().max().item()
                assert err<1e-4 and (truth.argmax(1)==check.argmax(1)).all(),err
                hard=manual(net,X[te],F.hardsigmoid)
                linear=manual(net,X[te],pwl)
                preds[te]=torch.stack([v.argmax(1) for v in (truth,hard,linear)],1).numpy()
                acc=(preds[te]==p['y'][te,None]).mean(0)
                print(seed,speaker,number,acc,'max error',round(err,8),'elapsed',round(time.time()-st,1),flush=True)
        print('overall',seed,(preds==p['y'][:,None]).mean(0),'changes',(preds!=preds[:,0,None]).sum(0),flush=True)
        with (out/(('' if front=='full' else front+'_')+f'gru_{number}_{seed}.csv')).open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['name','y','gru','hard','pwl16']);w.writerows(zip(p['names'],p['y'],*preds.T))
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 50,front=sys.argv[4] if len(sys.argv)>4 else 'full')

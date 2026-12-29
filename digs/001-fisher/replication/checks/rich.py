"""Input-matched RNN diagnostics. Fit from scratch using the same XX split."""
from common import *
import networks as n
from networks import torch,nn
class More(n.Digits):
    def __init__(self,d,c,h,l):
        super().__init__(d,h)
        if l!=1:self.rnn=nn.GRU(d,h,num_layers=l,batch_first=True,bidirectional=True,dropout=.15)
        if c!=10:self.head[-1]=nn.Linear(4*h,c)
def run(base,cache,tag,out):
    tr,y,te,ids=task(base,tag)
    C=len(np.unique(y));answer={};info=[]
    models=cache/tag
    models.mkdir(exist_ok=True,parents=True)
    # n.train has the same AdamW, label smoothing, epochs and fixed schedules as the original benchmark.
    for key in (['delta'] if tag=='arabic' else ['delta','mel2']):
        if key=='delta':
            A=patches(tr['cep']);B=patches(te['cep'])
            mu=A.mean(axis=(0,1));sd=A.std(axis=(0,1))+1.e-6
            X=torch.from_numpy(((A-mu)/sd).astype('f'));Q=torch.from_numpy(((B-mu)/sd).astype('f'))
            architecture='gru';n.build=lambda name:More(20,C,48,1)
        else:
            X=torch.from_numpy(tr['mel'].transpose(0,2,1).copy());Q=torch.from_numpy(te['mel'].transpose(0,2,1).copy())
            architecture='mel2';n.build=lambda name:More(40,C,80,2)
        for seed in SEEDS:
            p=models/f'{key}_{seed}.pt'
            start=time.time()
            if not (p.exists() and p.with_suffix('.json').exists()):
                meta=n.train(architecture,X,y,seed,p)
                meta.update(model=key,tag=tag,n=len(y),weights=digest(p))
                p.with_suffix('.json').write_text(json.dumps(meta))
            meta=json.loads(p.with_suffix('.json').read_text());assert meta['weights']==digest(p)
            info.append(meta)
            model=n.build(architecture)
            model.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'));model.eval()
            with torch.no_grad():answer[key+'_'+str(seed)]=torch.cat([model(x).argmax(1) for x in Q.split(256)]).numpy()
            print(key,tag,seed,meta['parameters'],round(time.time()-start,1),flush=True)
    output(out,'rich_'+tag,ids,answer)
    (out/('rich_'+tag+'.json')).write_text(json.dumps(info,indent=2))
    rates(out,'rich_'+tag,truth(tag,out))
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):
        run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))

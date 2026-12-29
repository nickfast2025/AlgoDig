"""An explicitly regional GRU readout. This process never opens a test label file."""
from pathlib import Path
import sys,time,csv,json,datetime,math
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'checks'))
from common import training,test_array,patches,SEEDS,read,digest,output
import networks as n
from rich import More
from networks import nn,torch
from torch.nn import functional as F

class Regions(More):
    def __init__(self):
        super().__init__(20,10,48,1)
        self.head=nn.Sequential(nn.Dropout(.25),nn.Linear(4*192,10))
        self.scale=nn.Parameter(torch.ones(4,192))
        self.shift=nn.Parameter(torch.zeros(4,192))
        self.register_buffer('importance',torch.tensor([math.sqrt(4*r) for r in (.6,.4/3,.4/3,.4/3)]).view(1,4,1))
    def readout(self,z):
        assert z.shape[1:]==(28,96)
        x=torch.stack([torch.cat([t.mean(1),t.amax(1)],dim=1)
            for t in (z,z[:,:12],z[:,8:20],z[:,16:])],dim=1)
        value=F.layer_norm(x,(192,))*self.scale+self.shift
        return self.head((value*self.importance).flatten(1))

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def store(file,x):file.write_text(json.dumps(x,indent=2),encoding='utf8')
def load(file):return json.loads(file.read_text(encoding='utf8'))
def freeze(folder,ref):
    scope=['pooling/plan.md','pooling/train.py','checks/rich.py','checks/common.py','fisher/recipe.py',
           'extension/transform.py','gru.py','front.py','features.py','blind/networks.py','blind/data.py']
    refs=['check_results/rich_main.csv','check_results/rich_main.json','hd_results/donor_net.csv',
        'hd_results/inventory.json','commands35_results/donor_net.csv','commands35_results/inventory.json']
    cfg=dict(sources={k:digest(ROOT/k) for k in scope},references={k:digest(ref/k) for k in refs})
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'protocol.json'
    if path.exists():
        found=load(path);found.pop('utc')
        assert found==cfg
    else:
        assert not list(folder.iterdir())
        store(path,dict(utc=utc(),**cfg))
        print('Frozen extra comparison',digest(path),flush=True)
def inputs(donor,sc,hd,ref):
    tr,y,_,used=training(donor/'blind/input',donor/'blind/train','main',('cep',))
    assert len(y)==len(used)==12000
    train=patches(tr['cep']);mu=train.mean((0,1));sd=train.std((0,1))+1e-6
    def norm(x):return torch.from_numpy(((x-mu)/sd).astype('f'))
    groups=[test_array(donor/'blind/input',i,('cep',)) for i in range(25,61)]
    result={}
    for name,nrows,dat,reference in [('main',18000,None,ref/'check_results/rich_main.csv'),
            ('sc',10730,sc,ref/'commands35_results/donor_net.csv'),('hd',10420,hd,ref/'hd_results/donor_net.csv')]:
        if dat is None:
            ids=np.concatenate([r[0] for r in groups])
            feat=np.concatenate([r[1]['cep'] for r in groups])
        else:
            inv=load(reference.parent/'inventory.json')
            for f in ('test/ids.npy','test/cep.npy'):assert digest(dat/f)==inv['files'][f]
            ids=np.load(dat/'test/ids.npy',allow_pickle=False)
            feat=np.load(dat/'test/cep.npy',allow_pickle=False)
        earlier=read(reference)
        assert len(ids)==len(set(ids))==nrows and list(ids)==[r['id'] for r in earlier] and not set(ids)&used
        result[name]=(ids,norm(patches(feat)),earlier)
    return norm(train),y,result
def predict(model,X):
    model.eval()
    with torch.no_grad():return torch.cat([model(a).argmax(1) for a in X.split(256)]).numpy()

def run(donor,cache,sc,hd,ref,folder,out):
    freeze(out,ref)
    if (out/'seal.json').exists():return
    folder.mkdir(exist_ok=True,parents=True)
    X,y,tests=inputs(donor,sc,hd,ref)
    old={v['seed']:v['weights'] for v in load(ref/'check_results/rich_main.json') if v['model']=='delta'}
    assert len(old)==len(SEEDS)==3
    metadata=[]
    pred={name:{} for name in tests}
    for seed in SEEDS:
        start=time.time();pt=folder/f'pool_{seed}.pt';record=pt.with_suffix('.json')
        model=cache/'main'/f'delta_{seed}.pt'
        assert digest(model)==old[seed]
        torch.manual_seed(seed);original=More(20,10,48,1)
        torch.manual_seed(seed);changed=Regions()
        assert all(torch.equal(a,b) for a,b in zip(original.rnn.parameters(),changed.rnn.parameters()))
        assert sum(t.numel() for t in original.parameters())==22474
        assert sum(t.numel() for t in changed.parameters())==29386
        original.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
        for name,(ids,q,earlier) in tests.items():
            previous=predict(original,q)
            assert previous.tolist()==[int(r['delta_'+str(seed)]) for r in earlier]
            pred[name]['delta_'+str(seed)]=previous
        print('Baseline reproduced, all 39150 recordings, seed',seed,flush=True)
        n.build=lambda name:Regions()
        if not (pt.exists() and record.exists()):
            meta=n.train('gru',X,y,seed,pt)
            meta.update(sha256=digest(pt),reference_weight=old[seed],training=12000)
            store(record,meta)
        meta=load(record)
        assert meta['seed']==seed and meta['epochs']==22 and meta['parameters']==29386
        assert meta['sha256']==digest(pt) and meta['reference_weight']==old[seed]
        metadata.append(meta)
        changed.load_state_dict(torch.load(pt,weights_only=True,map_location='cpu'))
        for name,(_,q,_) in tests.items():
            pred[name]['pool_'+str(seed)]=predict(changed,q)
        print('Pooled GRU completed',seed,'seconds',round(time.time()-start,1),flush=True)
    for name,(ids,_,_) in tests.items():output(out,name,ids,pred[name])
    store(out/'models.json',metadata)
    freeze(out,ref)
    files=['protocol.json','models.json','main.csv','sc.csv','hd.csv']
    store(out/'seal.json',dict(utc=utc(),files={q:digest(out/q) for q in files}))
    print('All three prediction sets sealed',digest(out/'seal.json'),flush=True)
if __name__=='__main__':
    with threadpool_limits(1,user_api='blas'):run(*map(Path,sys.argv[1:8]))

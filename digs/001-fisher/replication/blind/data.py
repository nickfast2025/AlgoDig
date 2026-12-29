"""Reader for blind runs. Evaluation does not receive the path to the answer keys."""
import numpy as np
import csv,sys,hashlib,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
SEEDS=(17,29,43)
ARMS={'transfer':(0,1),'small':(6,13),'main':(24,25)}

def test_array(inputdir,num,fields=('cep','mel','lengths')):
    with np.load(inputdir/f'A_{num:02d}.npz',allow_pickle=False) as f:
        assert set(f.files)=={'ids','cep','mel','lengths'} and f['ids'].shape==(500,)
        X={k:f[k] for k in fields}
        assert all(len(a)==500 and np.isfinite(a).all() for a in X.values())
        return f['ids'],X
def training(inputdir,trainkeys,arm,fields=('cep','mel','lengths')):
    n,_=ARMS[arm]
    groups=[f'A_{i:02d}' for i in range(1,n+1)] if n else sorted(p.stem for p in inputdir.glob('F_*.npz'))
    assert len(groups)==(n or 6)
    y=[];s=[];ids=[];X={k:[] for k in fields}
    for j,g in enumerate(groups):
        with np.load(inputdir/f'{g}.npz',allow_pickle=False) as f:
            with (trainkeys/f'{g}.csv').open() as fp:code={t['id']:int(t['digit']) for t in csv.DictReader(fp)}
            manifest=f['ids'];assert len(code)==500 and set(code)==set(manifest)
            ids.extend(manifest);classes=[code[item] for item in manifest]
            assert np.array_equal(np.bincount(classes),[50]*10)
            y.extend(classes); s.extend([j]*500)
            for k in X:X[k].append(f[k])
    assert len(ids)==len(set(ids))
    return {k:np.concatenate(v) for k,v in X.items()},np.array(y),np.array(s),set(ids)
def write_data(path,ids,dct):
    assert len(ids)==500
    p=path.with_suffix('.tmp')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['id',*dct])
        assert all(t.shape==(500,) and (t>=0).all() and (t<10).all() for t in dct.values())
        w.writerows(zip(ids,*dct.values()))
    p.replace(path)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def seal(folder):
    out={p.name:digest(p) for p in sorted(folder.glob('*.csv'))}
    (folder/'sealed.json').write_text(json.dumps(out,indent=2),encoding='utf-8')

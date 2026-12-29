"""Data, code, model and prediction manifests. The seal command has no path to test answers."""
from read_base import *
SEEDS=[17,29,43]
ALGORITHMS=['old','delta','pool','dscnn']
MODELS=['fisher_global','fisher_time']+ALGORITHMS[1:]
def fields(name):
    if name in MODELS[:2]:return [name]
    if name=='old':return MODELS[:2]
    return [name+'_'+str(i) for i in SEEDS]
def model_files(out,tag,key):return (out/(tag+'_'+key+'.csv'),out/(tag+'_'+key+'.json'))
def write_csv(path,head,rows):
    tmp=path.with_suffix('.part')
    with tmp.open('w',encoding='ascii',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(rows)
    tmp.replace(path)
def check_inputs(base,out,tag):
    info=get(out/(tag+'_inventory.json'))
    assert set(info['arrays'])=={'train/y.npy',*(s+'/'+k+'.npy' for s in ('train','test') for k in ('ids','mel','cep'))}
    for file,h in info['arrays'].items():assert sha(base/file)==h
    return info
def config(out):
    assert get(ROOT/'standard/record.json')['plan']==sha(ROOT/'standard/plan.md')
    base=get(out/'base.json');prep=get(out/'preparation.json')
    assert base['archive']==TRAIN_SHA and prep['archive']==TEST_SHA
    for manifest in (base,prep):
        for file,h in manifest['sources'].items():assert sha(ROOT/file)==h,file
    code=['standard/registry.py','standard/train_std.py','verify_standard.py','commands35/compare_full.py',
          'grid/segments.py','grid/gmm_grid.py','checks/common.py','checks/rich.py','pooling/train.py','gru.py',
          'blind/networks.py','extension/transform.py','fisher/recipe.py']
    files=['base.json','decoded.json','preparation.json','kws12_inventory.json','words35_inventory.json']
    for tag,C,n in [('kws12',12,4890),('words35',35,11005)]:
        info=get(out/(tag+'_inventory.json'))
        assert len(info['labels'])==C and info['tag']==tag and info['test']['n']==n
        assert info['train_removed']==sum(info['cross_check'].values())
        if C==12:assert info['labels']==WANTED and info['test']['noise']==408
        else:assert info['train']['n']+info['train_removed']==84843 and info['test']['noise']==0
    return dict(sources={k:sha(ROOT/k) for k in code},files={k:sha(out/k) for k in files},seeds=SEEDS,models=MODELS)
def register(out):
    cfg=config(out)
    p=out/'protocol.json'
    if not p.exists():
        assert not any(out.glob('*.csv'))
        put(p,dict(utc=utc(),**cfg))
    print('Fixed training configuration',validate_registry(out),flush=True)
def validate_registry(out):
    p=out/'protocol.json';cfg=get(p);cfg.pop('utc')
    assert cfg==config(out)
    return sha(p)
def validate(out,tag):
    assert tag in tasks
    ph=validate_registry(out);a=get(out/(tag+'_inventory.json'))
    N=a['test']['n'];C=len(a['labels'])
    files={'protocol.json':ph};ids=None
    for k in ALGORITHMS:
        pred,summary=model_files(out,tag,k)
        rows=csv_rows(pred);info=get(summary)
        assert info['protocol']==ph and info['task']==tag and info['name']==k and info['scores']==sha(pred)
        assert list(rows[0])==['id']+fields(k) and len(rows)==N
        if ids is None:ids=[t['id'] for t in rows]
        assert [t['id'] for t in rows]==ids and len(set(ids))==N
        assert all(0<=int(t[name])<C for name in fields(k) for t in rows)
        m=info['metadata']
        if k=='old':
            assert m['training_n']==a['train']['n'] and len(m['weights'])==64
        else:
            assert [v['seed'] for v in m['runs']]==SEEDS
            for q in m['runs']:
                assert q['name']==k and q['training_n']==a['train']['n'] and q['fingerprint']==ph
                assert q['epochs']==len(q['history'])==(30 if k=='dscnn' else 22) and len(q['weights'])==64
        for f in (pred,summary):files[f.name]=sha(f)
    return files,ids
def seal(out,tag):
    files,ids=validate(out,tag);path=out/(tag+'_seal.json')
    if not path.exists():put(path,dict(utc=utc(),files=files))
    assert get(path)['files']==files
    print('Sealed all systems',tag,len(ids),sha(path),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':register(Path(sys.argv[2]))
    elif sys.argv[1]=='seal':seal(Path(sys.argv[2]),sys.argv[3])
    else:raise ValueError('freeze or seal')

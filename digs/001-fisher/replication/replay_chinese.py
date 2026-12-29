"""Replay one task from scratch. Only compare with the archived digest after predicting."""
import argparse,sys,json,csv,hashlib,shutil
from pathlib import Path
from rerun import invoke,HERE

def run():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--archives",type=Path,help="Optional local MSWC folder with splits/zh-CN.tar.gz and audio/zh-CN.tar.gz")
    opts=p.parse_args()
    root=opts.output.resolve()
    assert not root.exists(), "Choose a fresh output directory"
    assert HERE not in root.parents
    m=root/'mlcommons';out=root/'many_results'
    tag='zh-CN'
    meta=json.loads((HERE/'checksums/mswc.json').read_text('utf8'))[tag]
    sys.path.insert(0,str(HERE/'many'))
    from inventory import plan,put,sha,get
    for kind in ('splits','audio'):
        rel=Path(kind)/(tag+'.tar.gz')
        if opts.archives:
            (m/kind).mkdir(parents=True,exist_ok=True)
            shutil.copyfile(opts.archives/rel,m/rel)
        else:invoke('many/acquire.py',m,kind,tag)
        assert sha(m/rel)==meta[kind+'_sha256'], "An archive differs from the original"
    (m/'metadata').mkdir(exist_ok=True)
    put(m/'metadata'/(tag+'.json'),plan(m/'splits'/(tag+'.tar.gz'),tag)[0])
    invoke('many/sound_input.py',m,out,tag)
    prepared=get(out/'inventory'/(tag+'.json'))
    print('Exact input match:',prepared['arrays']==meta['arrays'],flush=True)
    invoke('many/train_many.py',m/'prepared',m/'cache',out,tag)
    pred=out/'pred'/(tag+'.csv')
    put(out/'one_task_digest.json',{'prediction_sha256':sha(pred)})
    print('Exact original prediction file:',sha(pred)==meta['predictions_sha256'],flush=True)
    def load(p):
        with p.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
    keys=load(m/'prepared'/tag/'keys/test.csv')
    results=load(pred)
    assert len(keys)==len(results)==530 and all(k['id']==r['id'] for k,r in zip(keys,results))
    totals={s:sum(k['label']!=r[s] for k,r in zip(keys,results)) for s in results[0] if s!='id'}
    print('Test errors',totals,flush=True)
    put(out/'chinese_errors.json',totals)

if __name__=='__main__':run()

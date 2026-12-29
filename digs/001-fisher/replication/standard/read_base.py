"""Decode the official unaltered Google Speech Commands archive; store local temporary features."""
from pathlib import Path
from datetime import datetime,timezone
import sys,json,hashlib,csv,io
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,q):p.write_text(json.dumps(q,indent=2),encoding='utf8')
def get(p):return json.loads(p.read_text(encoding='utf8'))
TRAIN_SHA='af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58'
TEST_SHA='cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df'
GROUPS=['train','dev','test']
WANTED='down go left no off on right stop up yes _silence_ _unknown_'.split()
tasks=('kws12','words35')
def csv_rows(p):
    with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def build(archive,cache,out):
    sys.path.insert(0,str(ROOT/'commands35'))
    from prepare_full import load_archive,WIDTH
    assert sha(archive)==TRAIN_SHA and sha(ROOT/'standard/plan.md')==get(ROOT/'standard/record.json')['plan']
    cache.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    sources={k:sha(ROOT/k) for k in ['standard/plan.md','standard/record.json','standard/read_base.py',
              'commands35/prepare_full.py','blind/prepare.py','features.py','audiomnist.py','blind/data.py']}
    lock=out/'base.json'
    if lock.exists():assert get(lock)['sources']==sources
    else:put(lock,dict(utc=utc(),sources=sources,archive=TRAIN_SHA))
    raw=cache/'wave_features.bin';t=cache/'wave_features.csv'
    ledger=out/'decoded.json'
    if ledger.exists():
        p=get(ledger)
        assert sha(raw)==p['raw'] and sha(t)==p['manifest']
        return
    records,lists,bad,paths=load_archive(archive,raw)
    assert len(records)==105829==len(paths) and bad==[] and raw.stat().st_size==len(paths)*WIDTH*4
    with t.open('w',encoding='ascii',newline='') as f:
        w=csv.writer(f);w.writerow(['path','raw','pcm','full','speaker','word','split'])
        for name,*r in records:
            split='test' if name in lists['test'] else ('dev' if name in lists['dev'] else 'train')
            w.writerow([name,*r,split])
    put(ledger,dict(utc=utc(),raw=sha(raw),manifest=sha(t),size=len(paths),bad=bad))
    print('Decoded source files',len(records),flush=True)
if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):build(*map(Path,sys.argv[1:4]))
